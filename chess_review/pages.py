"""The three kinds of web page as HTML text: the list of games, one game, and the recurring mistakes.

The pages are plain files that can be served by any web server or opened from disk. They work without JavaScript, load
nothing from other sites, and everything that comes from chess.com or the model is escaped.
"""

from __future__ import annotations

import html
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

import chess
import chess.svg

from . import facts
from .pipeline import GameReview, outcome, safe_name

PLAYED, BEST = "#c8322f", "#1b64be"
BOARD_COLORS = {
    "square light": "#f3f5f3", "square dark": "#b4c0b9", "margin": "#22392f", "coord": "#dce6e0",
    "inner border": "#22392f", "outer border": "#22392f",
}
# The marks chess books use, so that a label is never told apart by colour alone.
SIGNS = {"inaccuracy": "?!", "mistake": "?", "blunder": "??"}
RESULTS = {"won": "Won", "lost": "Lost", "draw": "Draw", "unknown": "Result unknown"}
ENDINGS = {
    "checkmated": "by checkmate", "resigned": "by resignation", "timeout": "on time", "abandoned": "by abandonment",
    "agreed": "by agreement", "repetition": "by repetition", "stalemate": "by stalemate",
    "insufficient": "by insufficient material", "50move": "by the 50-move rule",
    "timevsinsufficient": "on time against insufficient material",
}
THEMES = {
    "allowed_mate": "Allowed a forced mate",
    "missed_mate": "Missed a forced mate",
    "dropped_defender": "Moved a piece that was guarding something",
    "loose_piece": "Left something that could be taken",
    "missed_capture": "Missed taking something weakly guarded",
    "allowed_double_attack": "Let one enemy piece attack two things at once",
    "missed_double_attack": "Missed attacking two things at once",
    "opened_line": "Stepped off a line that needed blocking",
    "weakened_king": "Weakened the king's cover",
    "weakened_pawns": "Weakened the pawn structure",
}
CLOCKS = ((180, "3 minutes or more left"), (60, "1 to 3 minutes left"), (20, "20 to 60 seconds left"), (0, "Under 20 seconds left"))
# Below this winning chance a move cannot lose the ten points that make a mistake.
ALREADY_LOST = facts.MISTAKE * 100
FEW_GAMES, FEW_MOVES = 10, 50
SPARK_POINTS = 48


@dataclass(frozen=True)
class Assets:
    """Where a page finds the shared files. The version changes with their contents, so browsers never keep old ones."""

    root: str
    version: str


def _e(text: object) -> str:
    return html.escape(str(text if text is not None else ""), quote=True)


def _paragraphs(text: str) -> str:
    return "".join(f"<p>{_e(p.strip())}</p>" for p in (text or "").split("\n") if p.strip())


def page_name(game: GameReview) -> str:
    return f"{safe_name(game.record.uuid)}.html"


def lichess_link(fen: str) -> str:
    return "https://lichess.org/analysis/standard/" + fen.replace(" ", "_")


def _layout(title: str, body: str, assets: Assets, *, player: str, here: str = "") -> str:
    def link(name: str, label: str) -> str:
        return f'<a href="{assets.root}{name}"{" aria-current=page" if here == name else ""}>{label}</a>'

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex"><meta name="referrer" content="no-referrer">
<title>{_e(title)}</title><link rel="icon" href="data:,">
<link rel="stylesheet" href="{assets.root}style.css?v={assets.version}">
<script src="{assets.root}app.js?v={assets.version}" defer></script></head>
<body>
<header class="band top"><b>{_e(player)}</b><nav>{link("index.html", "Games")}{link("mistakes.html", "Recurring mistakes")}</nav></header>
{body}
<footer class="band foot"><p>Moves are judged by Stockfish. Explanations are written by a language model from the engine's lines
and facts computed from the board, and can still be wrong. Piece drawings by Colin M.L. Burnett, from python-chess.</p></footer>
</body></html>
"""


def _when(game: GameReview, *, with_time: bool = False) -> str:
    if not game.record.end_time:
        return "date unknown"
    moment = datetime.fromtimestamp(game.record.end_time, tz=timezone.utc)
    text = moment.strftime("%d %b %Y, %H:%M UTC" if with_time else "%d %b %Y")
    return f'<time datetime="{moment:%Y-%m-%dT%H:%M:%SZ}"{" data-time" if with_time else ""}>{text}</time>'


def _outcome(game: GameReview) -> tuple[str, str]:
    kind, how = outcome(game.record)
    return kind, f"{RESULTS[kind]} {ENDINGS.get(how, f'({how})')}"


def _tag(label: str) -> str:
    return f'<span class="tag {_e(label)}"><b aria-hidden="true">{SIGNS.get(label, "")}</b> {_e(label.capitalize())}</span>'


def _explanation(game: GameReview, moment: facts.CriticalMoment):
    return game.review.explanations.get(moment.ply) if game.review else None


def _headline(game: GameReview, moment: facts.CriticalMoment) -> str:
    explanation = _explanation(game, moment)
    if explanation and explanation.headline.strip():
        return explanation.headline
    return f"{moment.best_san} was better than {moment.played_san}"


def _worst(game: GameReview) -> facts.CriticalMoment | None:
    return max(game.analysis.moments, key=lambda m: m.win_before - m.win_after, default=None)


def _board(moment: facts.CriticalMoment, pov: chess.Color) -> str:
    arrows = [chess.svg.Arrow(moment.played.from_square, moment.played.to_square, color=PLAYED + "d9")]
    if moment.best != moment.played:
        arrows.append(chess.svg.Arrow(moment.best.from_square, moment.best.to_square, color=BEST + "d9"))
    svg = chess.svg.board(chess.Board(moment.fen_before), orientation=pov, arrows=arrows, colors=BOARD_COLORS)
    label = f"The board before {moment.move_label} {moment.played_san}. Better was {moment.best_san}."
    return (
        f'<figure class="board">{svg.replace("<svg ", f"""<svg role="img" aria-label="{_e(label)}" """, 1)}'
        f'<figcaption><span class="key played"></span>Played {_e(moment.played_san)}'
        f'<span class="key best"></span>Better {_e(moment.best_san)}</figcaption></figure>'
    )


# --- the list of games ---


def _spark(curve: list[float]) -> str:
    """A thumbnail of the winning-chance curve, with fewer points than the game has moves."""
    if len(curve) < 2:
        return ""
    count = min(len(curve), SPARK_POINTS)
    picked = [curve[round(i * (len(curve) - 1) / (count - 1))] for i in range(count)]
    points = " ".join(f"{i * 100 / (count - 1):.1f},{100 - pct:.0f}" for i, pct in enumerate(picked))
    return (
        '<svg class="spark" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">'
        f'<path class="mid" d="M0 50H100"/><polyline points="{points}"/></svg>'
    )


def _row(game: GameReview) -> str:
    kind, ending = _outcome(game)
    worst, ctx = _worst(game), game.ctx
    counts = "".join(
        f'<span class="count {label}{"" if n else " none"}"><b aria-hidden="true">{SIGNS[label]}</b>{n}'
        f'<span class="sr"> {label if n == 1 else facts.PLURALS[label]}</span></span>'
        for label, n in reversed(game.analysis.counts.items())
    )
    return f"""<li class="game" data-kind="{_e(game.record.time_class or "unknown")}" data-result="{kind}">
  <div class="who"><h3><a href="games/{_e(page_name(game))}">vs {_e(ctx.opponent)}</a></h3><p class="muted">{_e(ending)}</p></div>
  <p class="what">{_e(_headline(game, worst)) if worst else "No move cost a meaningful share of the winning chances."}</p>
  <div class="counts">{counts}</div>
  {_spark(game.analysis.curve)}
  <p class="muted meta">{_when(game)}<br>{_e(ctx.time_control)}</p>
</li>"""


def _feature(game: GameReview, moment: facts.CriticalMoment) -> str:
    explanation = _explanation(game, moment)
    text = explanation.why if explanation else (moment.facts[0] if moment.facts else "")
    return f"""<article class="feature">
  <p class="muted">Costliest move against {_e(game.ctx.opponent)}, {_when(game)}</p>
  <h2><a href="games/{_e(page_name(game))}#ply-{moment.ply}">{_e(_headline(game, moment))}</a></h2>
  <p>{_tag(moment.label)} Winning chance {moment.win_before:.0f}% &rarr; {moment.win_after:.0f}%</p>
  {_paragraphs(text)}</article>"""


def index_page(games: list[GameReview], assets: Assets, *, player: str, unreadable: int = 0) -> str:
    """`games` is newest first."""
    latest = next((game for game in games if game.analysis.moments), None)
    feature = board = ""
    if latest:
        feature, board = _feature(latest, _worst(latest)), _board(_worst(latest), latest.pov)
    missing = (
        f'<p class="note">{unreadable} saved game{"s" if unreadable != 1 else ""} could not be read and '
        f'{"are" if unreadable != 1 else "is"} not listed.</p>' if unreadable else ""
    )
    rows = f'<ol class="games">{"".join(_row(game) for game in games)}</ol>' if games else (
        '<p class="note">No games reviewed yet. The first one appears here once it has been analysed.</p>'
    )
    body = f"""<main>
<section class="band hero"><div>
  <h1>What went wrong in {_e(player)}&rsquo;s chess games</h1>
  <p>Stockfish finds the moves that cost the most in each game, code works out what they changed on the board, and a
  language model explains it in plain English.</p>{feature}</div>{board}</section>
<section class="band"><div class="bar"><h2>Games</h2><form class="filters" hidden></form></div>
{missing}{rows}<p class="note" id="none" hidden>No games match these filters.</p></section>
</main>"""
    return _layout(f"{player}'s chess games", body, assets, player=player, here="index.html")


# --- one game ---


def _ply_name(ply: int, san: str) -> str:
    """`ply` counts from the usual starting position."""
    return f"{ply // 2 + 1}{'.' if ply % 2 == 0 else '...'} {san}"


def _chart(game: GameReview) -> str:
    """Winning chance after every move. The dots are links to the reviewed moves; app.js adds the values on hover."""
    curve, sans = game.analysis.curve, game.analysis.sans
    if len(curve) < 2 or len(curve) != len(sans) + 1:
        return '<p class="note">There is no graph for this game: its moves and scores do not line up.</p>'
    names = ["Start", *(_ply_name(ply, san) for ply, san in enumerate(sans, game.analysis.start))]
    last = len(curve) - 1
    points = " ".join(f"{i * 100 / last:.2f},{100 - pct:.1f}" for i, pct in enumerate(curve))
    dots = "".join(
        f'<a class="dot" href="#ply-{m.ply}" style="left:{(m.ply + 1) * 100 / last:.2f}%;top:{100 - m.win_after:.1f}%" '
        f'aria-label="{_e(m.label)}: {_e(names[m.ply + 1])}"></a>'
        for m in game.analysis.moments if m.ply < last
    )
    data = "|".join(f"{name}: {pct:.0f}%" for name, pct in zip(names, curve))
    rows = "".join(f"<tr><td>{_e(name)}</td><td>{pct:.0f}%</td></tr>" for name, pct in zip(names, curve))
    return f"""<section class="band chart"><h2>Winning chance after each move</h2>
<div class="plot" data-points="{_e(data)}">
  <span class="tick" style="top:0">100%</span><span class="tick" style="top:50%">50%</span><span class="tick" style="top:100%">0%</span>
  <div class="area"><svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label="Winning chance over the game. The table below has the numbers.">
  <path class="grid" d="M0 0H100M0 100H100"/><path class="mid" d="M0 50H100"/>
  <polygon points="0,100 {points} 100,100"/><polyline points="{points}"/></svg>{dots}</div></div>
<p class="muted">Each dot is a move explained below. Select one to jump to it.</p>
<details><summary>Show as a table</summary><div class="scroll"><table><thead><tr><th>Move</th><th>Winning chance after it</th></tr></thead>
<tbody>{rows}</tbody></table></div></details></section>"""


def _moment(game: GameReview, m: facts.CriticalMoment) -> str:
    explanation = _explanation(game, m)
    listed = "<ul>" + "".join(f"<li>{_e(fact)}</li>" for fact in m.facts) + "</ul>"
    if explanation:
        body = f"{_paragraphs(explanation.why)}{_paragraphs(explanation.idea)}<p class=\"lesson\">{_e(explanation.lesson)}</p>"
        if explanation.unverified_moves:
            body += (
                f'<p class="note">Check this one: it mentions {_e(", ".join(explanation.unverified_moves))}, '
                "which is not in the engine's lines.</p>"
            )
    else:
        left_out = game.review and game.review.explanations
        body = ('<p class="muted">The model left this move out.</p>' if left_out else "") + listed
    clock = ""
    if m.clock_after is not None and m.time_spent is not None:
        minutes, seconds = divmod(int(round(m.clock_after)), 60)
        clock = f" &middot; {m.time_spent:.0f}s spent, {minutes}:{seconds:02d} left"
    themes = ", ".join(f'<a href="../mistakes.html#{theme}">{_e(THEMES[theme])}</a>' for theme in m.themes)
    others = "".join(f"<li>{_e(a)}</li>" for a in m.alternatives)
    return f"""<article class="moment" id="ply-{m.ply}">
{_board(m, game.pov)}
<div><p>{_tag(m.label)} <b>{_e(m.move_label)} {_e(m.played_san)}</b></p>
<h2>{_e(_headline(game, m))}</h2>
<p class="muted">Winning chance {m.win_before:.0f}% &rarr; {m.win_after:.0f}%{clock}</p>
{body}
{f'<p class="muted">Seen here: {themes}</p>' if themes else ''}
<details><summary>Engine lines{' and facts' if explanation else ''}</summary>
<p><b>Best:</b> {_e(m.best_line)}</p><p><b>After the move played:</b> {_e(m.refutation_line or 'the game was over')}</p>
{f'<p><b>Other candidates:</b></p><ul>{others}</ul>' if others else ''}{listed if explanation else ''}
<p><a href="{_e(lichess_link(m.fen_before))}" target="_blank" rel="noopener">Open this position on Lichess</a></p></details></div>
</article>"""


def game_page(game: GameReview, assets: Assets, *, player: str) -> str:
    ctx, record, review = game.ctx, game.record, game.review
    ratings = f"{ctx.rating or '?'} vs {ctx.opponent_rating or '?'}"
    # The address comes from chess.com's data; never turn anything else into a link.
    source = (
        f' &middot; <a href="{_e(record.url)}" target="_blank" rel="noopener">Game on chess.com</a>'
        if record.url.startswith("https://www.chess.com/") else ""
    )
    if review and review.summary:
        summary = _paragraphs(review.summary)
    elif not game.analysis.moments:
        summary = "<p>No move cost a meaningful share of the winning chances.</p>"
    else:
        summary = ""
    found = ", ".join(
        f"{n} {label if n == 1 else facts.PLURALS[label]}" for label, n in reversed(game.analysis.counts.items()) if n
    )
    total, shown = sum(game.analysis.counts.values()), len(game.analysis.moments)
    only = f" Only the {shown} costliest of these {total} moves are shown below." if shown < total else ""
    writer = f"Explained by {_e(review.model)}, talking to {_e(ctx.player)}." if review and review.explanations else (
        "This page has the engine's facts only." if game.analysis.moments else ""
    )
    body = f"""<main>
<section class="band head"><p><a href="../index.html">All games</a></p>
<h1>{_e(ctx.player)} vs {_e(ctx.opponent)}</h1>
<p>{_e(_outcome(game)[1])}, playing {_e(ctx.color)}{f'. {_e(found.capitalize())}.' if found else '.'}</p>
<p class="muted">{_when(game, with_time=True)} &middot; {_e(ctx.time_control)} &middot; rated {_e(ratings)}{source}</p></section>
{f'<section class="band"><p class="note">{_e(game.notice)}</p></section>' if game.notice else ''}
{_chart(game)}
<section class="band">{f'<div class="summary">{summary}</div>' if summary else ''}<p class="muted">{writer}{only}</p>
{''.join(_moment(game, m) for m in game.analysis.moments)}</section>
</main>"""
    return _layout(f"{ctx.player} vs {ctx.opponent}", body, assets, player=player)


# --- recurring mistakes ---


@dataclass(frozen=True)
class Bar:
    label: str
    value: float
    text: str
    note: str = ""
    anchor: str = ""
    more: str = ""


def _bars(bars: Iterable[Bar], top: float) -> str:
    rows = "".join(
        f"""<li{f' id="{b.anchor}"' if b.anchor else ''}><p class="name">{_e(b.label)}{f' <span class="muted">{_e(b.note)}</span>' if b.note else ''}</p>
<div class="track"><span class="fill" style="width:{100 * b.value / top if top else 0:.1f}%"></span><b>{_e(b.text)}</b></div>{b.more}</li>"""
        for b in bars
    )
    return f'<ul class="bars">{rows}</ul>'


def _theme_bars(games: list[GameReview]) -> list[Bar]:
    seen: dict[str, list[tuple[GameReview, facts.CriticalMoment]]] = defaultdict(list)
    for game in games:
        for moment in game.analysis.moments:
            for theme in moment.themes:
                seen[theme].append((game, moment))
    bars = []
    for theme, found in sorted(seen.items(), key=lambda item: -len(item[1])):
        examples = "".join(
            f'<li><a href="games/{_e(page_name(game))}#ply-{m.ply}">{_e(_headline(game, m))}</a> '
            f'<span class="muted">{_e(m.move_label)} {_e(m.played_san)} vs {_e(game.ctx.opponent)}</span></li>'
            for game, m in found[:5]
        )
        more = f"<details><summary>{'Latest examples' if len(found) > 5 else 'Examples'}</summary><ul>{examples}</ul></details>"
        bars.append(Bar(THEMES[theme], len(found), str(len(found)), anchor=theme, more=more))
    return bars


def _rates(groups: Iterable[tuple[str, list[facts.PlayedMove]]]) -> list[Bar]:
    bars = []
    for label, moves in groups:
        if not moves:
            continue
        rate = 100 * sum(m.label in ("mistake", "blunder") for m in moves) / len(moves)
        few = "only " if len(moves) < FEW_MOVES else ""
        bars.append(Bar(label, rate, f"{rate:.1f}", f"{few}{len(moves)} move{'s' if len(moves) != 1 else ''}"))
    return bars


def _clock_group(seconds: float) -> str:
    return next(label for least, label in CLOCKS if seconds >= least)


def mistakes_page(games: list[GameReview], assets: Assets, *, player: str) -> str:
    reviewed = [m for game in games for m in game.analysis.moments]
    themes = _theme_bars(games)
    moves = [m for game in games for m in game.analysis.moves]
    open_moves = [m for m in moves if m.win_before >= ALREADY_LOST]
    timed = [m for m in open_moves if m.clock_after is not None]
    by_phase = _rates((p.capitalize(), [m for m in open_moves if m.phase == p]) for p in facts.PHASES)
    by_clock = _rates((label, [m for m in timed if _clock_group(m.clock_after) == label]) for _, label in CLOCKS)
    top = max((bar.value for bar in by_phase + by_clock), default=0)

    first = [bar.label for bar in themes if bar.value == themes[0].value]
    lead = ""
    if len(first) == 1:
        lead = f"<p>Most common: <b>{_e(first[0][0].lower() + first[0][1:])}</b>, in {themes[0].text} of {len(reviewed)} reviewed moves.</p>"
    few = (
        f'<p class="note">Only {len(games)} game{"s" if len(games) != 1 else ""} so far. '
        "Read this as a list of examples, not yet as habits.</p>" if 0 < len(games) < FEW_GAMES else ""
    )
    plain = sum(not m.themes for m in reviewed)
    if not reviewed:
        patterns = '<p class="note">Nothing to show yet.</p>'
    else:
        patterns = _bars(themes, themes[0].value if themes else 0) + (
            f'<p class="muted">{plain} of the {len(reviewed)} reviewed moves showed none of these.</p>' if plain else ""
        )
    untimed = len(open_moves) - len(timed)
    clock = _bars(by_clock, top) if by_clock else '<p class="note">None of these games has clock times.</p>'
    if by_clock and untimed:
        clock += f'<p class="muted">Left out for lack of a clock time: {untimed}.</p>'
    when = f"""<section class="band two"><div><h2>By stage of the game</h2>{_bars(by_phase, top)}</div>
<div><h2>By time left on the clock</h2>{clock}</div>
<p class="muted">Bars show mistakes and blunders per 100 moves: moves that cost at least 10 points of winning chance. Moves played
below a 10% winning chance are left out, since there was too little left to lose. A short bar can also mean that those games
were already decided. The first {facts.OPENING_MOVES} moves are the opening, and the
endgame starts when at most {facts.ENDGAME_PIECES} pieces besides kings and pawns are left.</p></section>""" if open_moves else ""
    body = f"""<main>
<section class="band head"><h1>Recurring mistakes</h1>{lead}
<p class="muted">From {len(games)} game{"s" if len(games) != 1 else ""} and {len(moves)} of {_e(player)}&rsquo;s own moves.</p></section>
<section class="band">{few}<h2>What was going on</h2>
<p class="muted">Counted from the board by code, not by the language model, over the costliest moves of each game. One move
can show several of these, and showing one does not prove it was the reason.</p>{patterns}</section>
{when}
</main>"""
    return _layout("Recurring mistakes", body, assets, player=player, here="mistakes.html")
