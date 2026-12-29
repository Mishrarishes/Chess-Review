"""Does giving the model computed facts make its explanations more accurate?

The model explains the same real moves twice. "facts" is the normal prompt. "engine only" leaves out everything
python-chess worked out (the facts and the lists of pieces) and keeps the position and Stockfish's lines. Apart from
naming the data they come with, the instructions are the same. The clock is left out of both, because a text that
mentions it would give away which prompt it came from.

    python -m evals.accuracy ask <username>    # analyse recent games, ask the model, write the marking sheet
    python -m evals.accuracy score             # after filling in marks.csv

Code looks for two kinds of suspicious claims by itself: moves that are in none of the engine lines, and pieces on
squares where they never stand. That is a hint and no verdict: it does not understand every sentence, skips plain pawn
moves such as "d5", and a move outside the lines can still be a real threat. The result that counts needs a person who
can read a chess position, so grade.html shows the texts in random order without saying which prompt they came from.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
import re
import sys
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import chess

from chess_review import cli, explain, models, pages
from chess_review.engine import EngineError
from chess_review.facts import CriticalMoment
from chess_review.fetch import FetchError, GameRecord, fetch_month, has_moves, to_record, validate_username
from chess_review.models import DEFAULT_MODEL, MODELS, Answer, ExplainError, UnusableAnswer, missing_credentials
from chess_review.pipeline import Settings, prepare, write_atomic

log = logging.getLogger("chess_review.evals")

ARMS = ("facts", "engine only")
# All texts of a game come from one answer per prompt, so more games say more than more moves of the same game.
MOVES_PER_GAME = 3
BUSY_WAITS_S = (30, 120)
OPTIONS = ("username", "model", "effort", "moves", "seconds")

COMPUTED = ("Student's pieces (", "Opponent's pieces: ", "Facts computed by a chess library:", "- ")
CLOCK_FACT = "You spent "
CLOCK_RULE = "- Mention the clock only if the facts show little time left or a very fast move.\n"
# What the instructions say about data that the "engine only" prompt does not have.
WITHOUT_FACTS = (
    ("the position, the list of pieces, the move", "the position, the move"),
    (", how the student's winning chances changed, and facts computed by a chess library.", ", and how the student's winning chances changed."),
    ("The engine lines and the listed facts are the ground truth.", "The engine lines are the ground truth."),
    ("check the piece list before saying where a piece is.", "check the position before saying where a piece is."),
)

PIECES = {name: kind for kind, name in enumerate(chess.PIECE_NAMES) if name}
_PIECE = rf"(?P<piece>{'|'.join(PIECES)})"
_SQUARE = r"[a-h][1-8]"
# "your", "White's", "the enemy", then up to two words such as "very active".
_OWNER = (
    r"(?:\b(?:(?P<me>your)|(?P<white>white(?:['’]s)?)|(?P<black>black(?:['’]s)?)"
    r"|(?P<them>their|(?:your |the )?opponent['’]s|enemy|opposing))\s+"
    rf"(?:(?!(?:{'|'.join(PIECES)}|an?|the|and|or|o[fnr]|in|to|at|by|for|from|with|against|is|was|that)s?\b)[\w-]+\s+){{0,2}})?"
)
_STANDS = r"(?:\s+(?:is|are|was|were|now|still|already|currently|sits?|sitting|stands?|standing|stays?|remains?|placed|stuck|left|alone))*\s+(?:on|at)\s+"
CLAIM_RES = (
    re.compile(_OWNER + rf"\b{_PIECE}{_STANDS}(?P<squares>{_SQUARE})\b", re.I),
    re.compile(_OWNER + rf"\b{_PIECE}s{_STANDS}(?P<squares>{_SQUARE}(?:(?:,\s*|\s+and\s+|,\s*and\s+){_SQUARE})*)\b", re.I),
    re.compile(_OWNER + rf"\b(?P<squares>{_SQUARE})[- ]{_PIECE}\b(?!\s+(?:break|push|advance|lever|thrust|storm|move)s?\b)", re.I),
)
# "you have no bishop on e3" and "a knight on f5 would be strong" do not say that the piece is there.
DENIED_RE = re.compile(r"(?:\bno|\bnot|\bwithout|\bnever|\bno longer|n['’]t(?: have)?)(?:\s+(?:an?|any|the|your|another))?\s*$", re.I)
WISHED_RE = re.compile(r"\s+(?:would|could|might)\b", re.I)


def prompts(arm: str, moments: list[CriticalMoment], ctx: explain.GameContext) -> tuple[str, str]:
    """(system, prompt) for one side of the comparison."""
    moments = [replace(m, facts=[fact for fact in m.facts if not fact.startswith(CLOCK_FACT)]) for m in moments]
    system, prompt = explain.SYSTEM_PROMPT, explain.build_prompt(moments, ctx)
    for old, new in ((CLOCK_RULE, ""), *(WITHOUT_FACTS if arm == "engine only" else ())):
        if old not in system:
            raise ValueError(f"The instructions changed, so this comparison needs updating too: {old!r} is gone")
        system = system.replace(old, new)
    if arm == "engine only":
        prompt = "\n".join(line for line in prompt.split("\n") if not line.startswith(COMPUTED))
    return system, prompt


def positions(moment: CriticalMoment) -> list[chess.Board]:
    """Every position in the engine lines that the model was shown."""
    start = chess.Board(moment.fen_before)
    after = start.copy()
    after.push(moment.played)
    found = [start, after]
    lines = [(start, moment.best_line), (after, moment.refutation_line)]
    for board, text in lines + [(start, a.split(" (")[0]) for a in moment.alternatives]:
        board = board.copy()
        for word in text.split():
            san = re.sub(r"^\d+\.+", "", word)
            if san:
                board.push_san(san)
                found.append(board.copy())
    return found


def misplaced_pieces(text: str, moment: CriticalMoment) -> list[str]:
    """Claims such as "your knight on f3" that are true in none of the positions shown, each piece and square once."""
    boards = positions(moment)
    me = boards[0].turn
    wrong: dict[tuple, str] = {}
    for pattern in CLAIM_RES:
        for claim in pattern.finditer(text):
            if DENIED_RE.search(text, 0, claim.start()) or WISHED_RE.match(text, claim.end()):
                continue
            colors = chess.COLORS
            for group, color in (("me", me), ("them", not me), ("white", chess.WHITE), ("black", chess.BLACK)):
                if claim[group]:
                    colors = [color]
            kind = PIECES[claim["piece"].lower()]
            for name in re.findall(_SQUARE, claim["squares"].lower()):
                square = chess.parse_square(name)
                if not any(board.piece_at(square) == chess.Piece(kind, color) for board in boards for color in colors):
                    wrong.setdefault((kind, square), claim[0].strip())
    return sorted(wrong.values())


def recent_games(username: str, now: datetime) -> list[GameRecord]:
    """Newest first, from this month and the two before it. Taking them in order keeps anyone from picking good ones."""
    found = []
    year, month = now.year, now.month
    for _ in range(3):
        games, _ = fetch_month(username, year, month)
        for game in games:
            try:
                if game.get("rules") == "chess" and has_moves(game):
                    found.append(to_record(game, username))
            except FetchError as e:
                log.warning("Leaving out %s: %s", game.get("url"), e)
        year, month = (year, month - 1) if month > 1 else (year - 1, 12)
    return sorted(found, key=lambda record: record.end_time, reverse=True)


def patient_ask(args: argparse.Namespace, system: str, prompt: str) -> Answer:
    """One answer. If the model is only busy, wait and ask again."""
    for wait in (*BUSY_WAITS_S, None):
        try:
            return models.ask(args.model, system=system, prompt=prompt, schema=explain.OUTPUT_SCHEMA, effort=args.effort)
        except ExplainError as e:
            if not e.retryable or wait is None:
                raise
            log.warning("%s Asking again in %d seconds.", e, wait)
            time.sleep(wait)
    raise AssertionError("not reached")


def ask(args: argparse.Namespace) -> None:
    username = validate_username(args.username)
    if problem := missing_credentials(args.model):
        raise ExplainError(problem)
    path = args.out / "answers.json"
    options = {"username": username} | {name: getattr(args, name) for name in OPTIONS[1:]}
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else options | {"items": [], "games": [], "skipped": {}}
    if {name: data[name] for name in OPTIONS} != options:
        raise ValueError(f"{path} belongs to a run with other options. Use another --out folder.")
    check_unmarked(args.out)
    settings = Settings(args.out, None, seconds=args.seconds, max_moments=MOVES_PER_GAME)
    for record in recent_games(username, datetime.now(timezone.utc)):
        left = args.moves - len(complete_pairs(data["items"])) // len(ARMS)
        if left <= 0:
            break
        if record.uuid in data["games"] or record.uuid in data["skipped"]:
            continue
        ctx, analysis = prepare(record, settings)
        moments = analysis.moments[:left]
        reviews = {}
        try:
            for arm in ARMS if moments else ():
                answer = patient_ask(args, *prompts(arm, moments, ctx))
                reviews[arm] = explain._to_review(explain._parse(answer.text, args.model), args.model, moments, 0, 0)
        except UnusableAnswer as e:  # asking the same thing again would get stuck here every time
            log.warning("Leaving out %s: %s", record.url, e)
            data["skipped"][record.uuid] = f"{arm}: {e}"
        else:
            # Only the first answer counts: the app's second try would hide how often the first one is wrong.
            for moment in moments:
                for arm, review in reviews.items():
                    e = review.explanations.get(moment.ply)
                    data["items"].append({
                        "game": record.uuid, "ply": moment.ply, "arm": arm, "moment": moment.to_dict(),
                        "paragraphs": [e.headline, e.why, e.idea, e.lesson] if e else None,
                    })
            data["games"].append(record.uuid)
        write_atomic(path, json.dumps(data, indent=1))  # after every game, so a used-up quota loses nothing
    items = shuffled(data["items"])
    if len(items) < args.moves * len(ARMS):
        log.warning("Only %d of %d moves: there are no more games from the last three months.", len(items) // len(ARMS), args.moves)
    check_unmarked(args.out)  # again: this took a while, and the earlier sheet may have been in use
    # The numbers on the sheet stay tied to these texts, whatever a later run adds to the answers.
    data["sheet"] = [identity(item) for item in items]
    write_atomic(path, json.dumps(data, indent=1))
    write_sheet(args.out, items)


def check_unmarked(out: Path) -> None:
    if has_marks(out / "marks.csv"):
        raise ValueError(f"{out / 'marks.csv'} already has marks, so this run is closed. Use another --out folder for more.")


def identity(item: dict) -> list:
    return [item["game"], item["ply"], item["arm"]]


def complete_pairs(items: list[dict]) -> list[dict]:
    """The texts of moves that both prompts explained. A single one could not be compared with anything."""
    written = Counter((item["game"], item["ply"]) for item in items if item["paragraphs"])
    return [item for item in items if written[item["game"], item["ply"]] == len(ARMS)]


def shuffled(items: list[dict]) -> list[dict]:
    """The texts that can be compared, in random order."""
    items = complete_pairs(items)
    random.Random(len(items)).shuffle(items)
    return items


def read_marks(path: Path) -> list[tuple[str, str, str]]:
    """(text, wrong_claims, note) per row. Spreadsheet programs may add a byte order mark, which is dropped."""
    rows = list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()))
    if not all(row.get("text") and row.get("wrong_claims") is not None for row in rows):
        raise ValueError(f"{path} must keep its columns: text,wrong_claims,note (separated by commas)")
    return [(row["text"].strip(), row["wrong_claims"].strip(), (row.get("note") or "").strip()) for row in rows]


def has_marks(path: Path) -> bool:
    return path.exists() and any(mark or note for _, mark, note in read_marks(path))


def write_sheet(out: Path, items: list[dict]) -> None:
    marks = out / "marks.csv"
    rows = []
    for number, item in enumerate(items, 1):
        m = CriticalMoment.from_dict(item["moment"])
        text = "".join(pages._paragraphs(p) for p in item["paragraphs"])
        rows.append(
            f'<article class="moment">{pages._board(m, chess.Board(m.fen_before).turn)}<div><h2>Text {number}</h2>{text}'
            f"<p><b>Played:</b> {pages._e(m.move_label + m.played_san)}. Winning chance {m.win_before:.0f}% before it, "
            f"{m.win_after:.0f}% after it.</p><p><b>Best line:</b> {pages._e(m.best_line)}</p>"
            f"<p><b>After the move played:</b> {pages._e(m.refutation_line or '(game over)')}</p>"
            f"<p><b>Other candidates:</b> {pages._e('; '.join(m.alternatives) or 'none')}</p>"
            f'<p><a href="{pages._e(pages.lichess_link(m.fen_before))}" target="_blank" rel="noopener">Open on Lichess</a></p></div></article>'
        )
    style = (Path(pages.__file__).parent / "web" / "style.css").read_text(encoding="utf-8")
    write_atomic(out / "grade.html", (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Marking sheet</title><style>{style}</style></head><body>'
        '<main class="band"><h1>How many claims in each text are wrong?</h1><p>Count every statement about the position that '
        "is false. Write the number next to the text's number in marks.csv, 0 if everything is right.</p>"
        f'{"".join(rows)}</main></body></html>'
    ))
    write_atomic(marks, "text,wrong_claims,note\n" + "".join(f"{n},,\n" for n in range(1, len(rows) + 1)))
    print(f"Read {(out / 'grade.html').resolve()}\nand fill in {marks.resolve()}, then run: python -m evals.accuracy score --out {out}")


def by_chance(games: list[int]) -> float:
    """How often a total at least this lopsided comes up if the two prompts are equally good.

    `games` has one number per game: moves where the facts did better minus moves where they did worse. If the prompts
    are equally good, each game could just as well have gone the other way, so this counts all the ways to flip whole
    games. Counting single moves would claim too much, because all texts of a game come from the same answer.
    """
    totals = Counter([0])
    for game in games:
        flipped: Counter[int] = Counter()
        for total, ways in totals.items():
            flipped[total + game] += ways
            flipped[total - game] += ways
        totals = flipped
    return sum(ways for total, ways in totals.items() if abs(total) >= abs(sum(games))) / 2 ** len(games)


def compare(title: str, claim: str, found: dict[tuple, dict[str, int]]) -> str:
    """One line per prompt, over the moves for which both prompts have a result. Keys are (game, ply)."""
    pairs = {key: counts for key, counts in found.items() if set(counts) == set(ARMS)}
    lines = [f"{title} ({len(pairs)} moves from {len({game for game, _ in pairs})} games)"]
    if not pairs:
        return lines[0] + "\n  nothing to compare yet"
    for arm in ARMS:
        counts = [pair[arm] for pair in pairs.values()]
        lines.append(f"  {arm:<12} {sum(n > 0 for n in counts)} of {len(pairs)} texts have a {claim} claim ({sum(counts)} in total)")
    games: Counter[str] = Counter()
    better = worse = 0
    for (game, _), pair in pairs.items():
        facts, engine = (pair[arm] for arm in ARMS)
        better, worse = better + (facts < engine), worse + (facts > engine)
        games[game] += (facts < engine) - (facts > engine)
    lines.append(f"  facts were better for {better} moves, worse for {worse}, equal for {len(pairs) - better - worse}")
    if better + worse:
        p = by_chance(list(games.values()))
        lines.append(
            f"  if both prompts were equally good, a difference this large would still come up in "
            f"{f'{p:.1%}' if p >= 0.001 else 'less than 0.1%'} of such tests" + ("" if p < 0.05 else ", so this proves nothing yet")
        )
    return "\n".join(lines)


def score(args: argparse.Namespace) -> None:
    data = json.loads((args.out / "answers.json").read_text(encoding="utf-8"))
    suspicious: dict[tuple, dict[str, int]] = {}
    marked: dict[tuple, dict[str, int]] = {}
    if "sheet" not in data:
        raise ValueError("There is no marking sheet yet; run ask again until it is finished")
    texts = {tuple(identity(item)): item for item in data["items"]}
    items = [texts[tuple(key)] for key in data["sheet"]]
    rows = read_marks(args.out / "marks.csv")
    if sorted(text for text, _, _ in rows) != sorted(str(n) for n in range(1, len(items) + 1)):
        raise ValueError(f"marks.csv does not have exactly the texts 1 to {len(items)}, each once")
    marks = {text: mark for text, mark, _ in rows}
    blank = 0
    for number, item in enumerate(items, 1):
        key, moment = (item["game"], item["ply"]), CriticalMoment.from_dict(item["moment"])
        text = " ".join(item["paragraphs"])
        claims = explain.unknown_moves(text, moment.allowed_moves) + misplaced_pieces(text, moment)
        suspicious.setdefault(key, {})[item["arm"]] = len(claims)
        mark = marks[str(number)]
        if not mark:
            blank += 1  # not the same as 0 wrong claims
        elif not re.fullmatch(r"\d{1,2}", mark):
            raise ValueError(f"marks.csv, text {number}: {mark!r} is not a number of wrong claims")
        else:
            marked.setdefault(key, {})[item["arm"]] = int(mark)
    print(f"{data['model']}, effort {data['effort']}, {len({item['game'] for item in items})} games\n")
    print(compare("Marked by hand", "wrong", marked), "\n")
    print(compare("Found by code, a hint only: moves outside the lines, pieces on wrong squares", "suspicious", suspicious))
    if blank:
        print(f"\n{blank} texts are not marked yet; their moves are left out of the first table.")
    for arm in ARMS:
        if missing := sum(item["paragraphs"] is None and item["arm"] == arm for item in data["items"]):
            print(f'\nThe answers to "{arm}" left out {missing} moves they were asked for; those moves are not compared.')
    for game, why in data["skipped"].items():
        print(f"\nGame {game} is not compared, because there was no usable answer to one prompt ({why})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.accuracy", description=__doc__.split("\n")[0])
    commands = p.add_subparsers(dest="command", required=True)
    a = commands.add_parser("ask", help="analyse recent games and ask the model about the same moves twice")
    a.add_argument("username")
    a.add_argument("--moves", type=int, default=30, help="how many moves to compare (default: 30)")
    a.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL, help=f"default: {DEFAULT_MODEL}, which has a free tier; Claude is paid")
    a.add_argument("--effort", choices=("low", "medium", "high"), default="high")
    a.add_argument("--seconds", type=float, default=0.5, help="Stockfish thinking time per position (default: 0.5)")
    s = commands.add_parser("score", help="compare the two prompts")
    for command in (a, s):
        command.add_argument("--out", type=Path, default=Path("reviews/accuracy"), help="default: ./reviews/accuracy")
    args = p.parse_args(argv)
    if args.command == "ask" and not (1 <= args.moves <= 200 and 0.05 <= args.seconds <= 30):
        p.error("--moves must be between 1 and 200, --seconds between 0.05 and 30")
    cli.setup_logging(False)
    try:
        ask(args) if args.command == "ask" else score(args)
    except ExplainError as e:
        log.error("Error: %s\nFinished games are saved; run the same command again to go on.", e)
        return 1
    except (FetchError, EngineError, ValueError, KeyError, OSError) as e:
        log.error("Error: %s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
