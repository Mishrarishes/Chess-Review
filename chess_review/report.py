"""Render a review as a self-contained HTML page (boards are inline SVG, no external assets)."""

from __future__ import annotations

import html
from datetime import datetime, timezone

import chess
import chess.svg

from .explain import GameContext, Review
from .facts import PLURALS, CriticalMoment

CSS = """
:root { --bg:#f7f6f3; --card:#fff; --text:#1f1f1f; --muted:#666; --line:#e3e1dc; --accent:#2e7d4f;
        --inaccuracy:#c59000; --mistake:#d9731a; --blunder:#c62828; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#161616; --card:#212121; --text:#ececec; --muted:#a3a3a3; --line:#333; --accent:#5fbf86; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:16px/1.55 system-ui, -apple-system, sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 1.5rem; margin: 0 0 4px; }
.meta, .muted { color: var(--muted); }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px; margin-top:18px; }
.counts span { margin-right: 16px; }
.moment { display:grid; grid-template-columns: minmax(0, 340px) minmax(0, 1fr); gap: 20px; }
@media (max-width: 720px) { .moment { grid-template-columns: 1fr; } }
.moment svg.board { width:100%; height:auto; display:block; }
.tag { display:inline-block; padding:1px 8px; border-radius:999px; color:#fff; font-size:.8rem; font-weight:600;
       text-transform:capitalize; vertical-align:middle; }
.tag.inaccuracy { background:var(--inaccuracy); } .tag.mistake { background:var(--mistake); }
.tag.blunder { background:var(--blunder); }
h2 { font-size: 1.15rem; margin: 0 0 6px; }
.moves { font-family: ui-monospace, Menlo, monospace; font-size: .92rem; }
.played { color: var(--blunder); font-weight: 600; } .best { color: var(--accent); font-weight: 600; }
.lesson { border-left: 3px solid var(--accent); padding-left: 10px; font-weight: 600; }
details { margin-top: 10px; } summary { cursor: pointer; color: var(--muted); }
details ul { padding-left: 18px; } a { color: var(--accent); }
.warn { color: var(--mistake); font-size: .9rem; }
.curve { width:100%; height:auto; }
.curve .area { fill: var(--accent); opacity:.15; } .curve .lineplot { fill:none; stroke:var(--accent); stroke-width:2; }
.curve .mid { stroke: var(--line); stroke-dasharray: 4 4; } .curve circle { fill: var(--blunder); }
"""


def _e(text: str) -> str:
    return html.escape(text or "", quote=True)


def _paragraphs(text: str) -> str:
    return "".join(f"<p>{_e(p.strip())}</p>" for p in (text or "").split("\n") if p.strip())


def _board_svg(moment: CriticalMoment, pov: chess.Color) -> str:
    board = chess.Board(moment.fen_before)
    arrows = [chess.svg.Arrow(moment.played.from_square, moment.played.to_square, color="red")]
    if moment.best != moment.played:
        arrows.append(chess.svg.Arrow(moment.best.from_square, moment.best.to_square, color="green"))
    svg = chess.svg.board(board, orientation=pov, arrows=arrows, size=340, coordinates=True)
    return svg.replace("<svg ", '<svg class="board" role="img" aria-label="Position before the move" ', 1)


def _curve_svg(curve: list[float], marks: list[int]) -> str:
    """The player's winning chance after every ply; dots mark the reviewed moves."""
    if len(curve) < 2:
        return ""
    width, height, pad = 640, 140, 8
    step = (width - 2 * pad) / (len(curve) - 1)

    def point(i: int, pct: float) -> tuple[float, float]:
        return pad + i * step, pad + (height - 2 * pad) * (1 - pct / 100)

    coords = [point(i, pct) for i, pct in enumerate(curve)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    area = f"M{pad},{height - pad} L" + " L".join(f"{x:.1f},{y:.1f}" for x, y in coords) + f" L{coords[-1][0]:.1f},{height - pad} Z"
    dots = "".join(
        f'<circle cx="{coords[i][0]:.1f}" cy="{coords[i][1]:.1f}" r="4"><title>ply {i}</title></circle>'
        for i in marks if 0 <= i < len(coords)
    )
    mid = pad + (height - 2 * pad) / 2
    return (
        f'<svg class="curve" viewBox="0 0 {width} {height}" role="img" aria-label="Your winning chance over the game">'
        f'<line class="mid" x1="{pad}" y1="{mid}" x2="{width - pad}" y2="{mid}"/>'
        f'<path class="area" d="{area}"/><polyline class="lineplot" points="{line}"/>{dots}</svg>'
    )


def _lichess_link(fen: str) -> str:
    return "https://lichess.org/analysis/standard/" + fen.replace(" ", "_")


def render_html(
    *,
    ctx: GameContext,
    game_url: str,
    end_time: int,
    pov: chess.Color,
    moments: list[CriticalMoment],
    counts: dict[str, int],
    curve: list[float],
    review: Review | None,
) -> str:
    played_on = datetime.fromtimestamp(end_time, tz=timezone.utc).strftime("%d %b %Y, %H:%M UTC") if end_time else ""
    title = f"{ctx.player} vs {ctx.opponent}"
    count_html = "".join(
        f"<span><b>{n}</b> {label if n == 1 else PLURALS[label]}</span>" for label, n in counts.items()
    )

    sections = []
    for m in moments:
        explanation = review.explanations.get(m.ply) if review else None
        if explanation:
            body = (
                f"<h2>{_e(explanation.headline)}</h2>"
                f"{_paragraphs(explanation.why)}{_paragraphs(explanation.idea)}"
                f'<p class="lesson">{_e(explanation.lesson)}</p>'
            )
            if explanation.unverified_moves:
                body += (
                    f'<p class="warn">Check this one: it mentions {_e(", ".join(explanation.unverified_moves))}, '
                    "which is not in the engine lines.</p>"
                )
        else:
            body = "<h2>Engine facts</h2><ul>" + "".join(f"<li>{_e(f)}</li>" for f in m.facts) + "</ul>"
        clock = ""
        if m.clock_after is not None and m.time_spent is not None:
            minutes, seconds = divmod(int(round(m.clock_after)), 60)
            clock = f" &middot; {m.time_spent:.0f}s spent, {minutes}:{seconds:02d} left"
        alternatives = "".join(f"<li>{_e(a)}</li>" for a in m.alternatives)
        facts = "".join(f"<li>{_e(f)}</li>" for f in m.facts) if explanation else ""
        sections.append(f"""
<section class="card moment">
  <div>{_board_svg(m, pov)}
    <p class="muted">Red: your move. Green: engine's move. <a href="{_e(_lichess_link(m.fen_before))}" target="_blank" rel="noopener">Open on Lichess</a></p>
  </div>
  <div>
    <p><span class="tag {_e(m.label)}">{_e(m.label)}</span>
       <span class="moves">{_e(m.move_label)}<span class="played">{_e(m.played_san)}</span>
       (better: <span class="best">{_e(m.best_san)}</span>)</span></p>
    <p class="muted">Winning chance {m.win_before:.0f}% &rarr; {m.win_after:.0f}%{clock}</p>
    {body}
    <details><summary>Engine lines{' and facts' if facts else ''}</summary>
      <p class="moves">Best: {_e(m.best_line)}</p>
      <p class="moves">After your move: {_e(m.refutation_line or '(game over)')}</p>
      {f'<p>Other candidates:</p><ul class="moves">{alternatives}</ul>' if alternatives else ''}
      {f'<ul>{facts}</ul>' if facts else ''}
    </details>
  </div>
</section>""")

    summary = ""
    if review and review.summary:
        summary = f'<section class="card"><h2>Summary</h2>{_paragraphs(review.summary)}</section>'
    elif not moments:
        summary = '<section class="card"><h2>Clean game</h2><p>No moves cost you a meaningful share of your winning chances.</p></section>'
    footer = (
        f"Explanations by {_e(review.model)}. Engine lines by Stockfish."
        if review and review.explanations
        else "Engine-only review (no explanations requested)."
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(title)}</title><style>{CSS}</style></head>
<body><main>
<h1>{_e(title)}</h1>
<p class="meta">{_e(ctx.time_control)} &middot; you played {_e(ctx.color)} &middot; {_e(ctx.result)} &middot; {_e(played_on)}
  &middot; <a href="{_e(game_url)}" target="_blank" rel="noopener">game on chess.com</a></p>
<section class="card"><p class="counts">{count_html}</p>{_curve_svg(curve, [m.ply + 1 for m in moments])}
  <p class="muted">Your winning chance after each move. Dots mark the moves reviewed below.</p></section>
{summary}
{''.join(sections)}
<p class="muted">{footer}</p>
</main></body></html>
"""
