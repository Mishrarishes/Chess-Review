# chess-review

Reviews your latest chess.com game: Stockfish finds the moves that cost you the most, a chess library works out *why* (what your move stopped protecting, what it let the opponent do, what the better move wins), and Claude turns those facts into a plain-English explanation. The output is an HTML page with a board, arrows and an explanation for each mistake.

```
chess.com API ─► PGN ─► Stockfish (every position) ─► costliest moves ─► facts (python-chess) ─► Claude ─► HTML report
```

## Setup (macOS)

```bash
brew install stockfish python@3.12
cd chess-review
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

For the explanations you need an Anthropic API key from your own account at console.anthropic.com. Keep it out of the code and out of git:

```bash
export ANTHROPIC_API_KEY=...   # current shell only
```

## Usage

```bash
# Free: engine analysis + computed facts, no Claude call
.venv/bin/python -m chess_review rishesmishra --no-llm --open

# Free: print exactly what would be sent to Claude
.venv/bin/python -m chess_review rishesmishra --show-prompt

# Full review of your latest rapid game
.venv/bin/python -m chess_review rishesmishra --open

# A specific game, a different time control, deeper analysis
.venv/bin/python -m chess_review rishesmishra --game-url https://www.chess.com/game/live/184905239252
.venv/bin/python -m chess_review rishesmishra --time-class blitz
.venv/bin/python -m chess_review rishesmishra --seconds 1.5
```

Reports go to `./reviews/`. Each game's explanation is saved next to its report, so running the same game again doesn't call Claude again (pass `--refresh` to force a new call). Run `--help` for all options.

## How the explanations stay accurate

Language models misread chess positions when they reason from scratch. So Claude is never asked to calculate anything:

1. **Stockfish** scores every position. A move is reviewed when it lowers your expected score by at least 5 points out of 100 (inaccuracy), 10 (mistake) or 15 (blunder). Expected score uses the Lichess win-percentage curve, so going from +6 to +4 doesn't count but going from +1 to −1 does. Thresholds are in `chess_review/facts.py`.
2. **python-chess** computes facts for each reviewed move: pieces the moved piece stopped protecting, pieces left loose, lines your move opened, whether the opponent's best reply is a check, capture or double attack, material and passed pawns at the end of each engine line, king safety (only while the opponent still has attacking pieces), and your clock.
3. **Claude** (`claude-opus-5-5`) gets the engine lines, the facts and the full piece list, and is told to mention only moves from those lines. Every piece move or capture in its answer is checked against the lines. If it names one that isn't there, the request is retried once, and anything still unverified is flagged in the report.

If the model declines a request, the API automatically retries it on a fallback model (`fallbacks: "default"`).

## Cost

One Claude request per game covers all reviewed moves. It's billed at Opus 5.5 list prices ($4 per million input tokens, $20 per million output tokens). The tool logs the real token count and an estimated cost after each call; check that rather than relying on any estimate here. `--max-moments` (default 6) and `--effort` (default `high`) are the main things that change the cost. `--no-llm` and `--show-prompt` are free.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -t .
```

The tests stub out chess.com and the Claude API, so they make no network calls and cost nothing.

## Notes

- **Engine results vary slightly between runs.** Stockfish searches for a fixed time on several threads, so evaluations shift a little each run. Use a larger `--seconds` for steadier results.
- **chess.com caching.** The API may serve cached data, so a game you just finished can take a little while to appear.
- **Fair play.** Only finished games are reviewed. Using an engine during a live game breaks chess.com's rules.
- **Licences.** Stockfish and python-chess are GPL-3.0. That's fine for personal use; it matters only if you distribute this.
