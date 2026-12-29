# chess-review

Reviews your chess.com games: Stockfish finds the moves that cost you the most, a chess library works out *why* (what your move stopped protecting, what it let the opponent do, what the better move wins), and a language model turns those facts into a plain-English explanation. The result is a small website: a list of your games, a page per game with a board and an explanation for each mistake, and a page that adds up your recurring mistakes. It can watch your account, review every game soon after it ends, and email you a link.

```
chess.com API ─► PGN ─► Stockfish (every position) ─► costliest moves ─► facts (python-chess) ─► Gemini ─► website + email with a link
```

## Setup (macOS)

```bash
brew install stockfish python@3.12
cd chess-review
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Settings are environment variables. Keep them out of the code and out of git.

| Variable | Needed for | What it is |
|---|---|---|
| `GEMINI_API_KEY` | explanations | Free key from [AI Studio](https://aistudio.google.com/docs/api-key). Use a Google project without billing, so it cannot cost anything |
| `GMAIL_ADDRESS` | email | The Gmail account that sends the reviews |
| `GMAIL_APP_PASSWORD` | email | An [app password](https://myaccount.google.com/apppasswords) for that account, not your normal password. Needs 2-Step Verification; work and school accounts often don't offer it |
| `EMAIL_TO` | optional | Where the emails go. Default: `GMAIL_ADDRESS` |
| `SITE_URL` | optional | Where you host the website, for example `https://chess.example.com`. Emails then link to the review; without it they contain the full text. Needs `CHESSCOM_USERNAME`, the player whose games that site shows |
| `CHESSCOM_USERNAME` | optional | Saves typing the username |
| `STOCKFISH_PATH` | optional | If `stockfish` is not on your `PATH` |

## Review one game

```bash
# Full review of your latest rapid game
.venv/bin/python -m chess_review rishesmishra --open

# Latest blitz game, and send an email about it too
.venv/bin/python -m chess_review rishesmishra --time-class blitz --email

# No model call: engine analysis and computed facts only
.venv/bin/python -m chess_review rishesmishra --no-llm --open

# Print exactly what would be sent to the model
.venv/bin/python -m chess_review rishesmishra --show-prompt

# A specific game, another model, deeper analysis
.venv/bin/python -m chess_review rishesmishra --game-url https://www.chess.com/game/live/184905239252
.venv/bin/python -m chess_review rishesmishra --model gemini-4-hydrogen
.venv/bin/python -m chess_review rishesmishra --seconds 1.5
```

Run `--help` for all options.

## The website

Every review updates the website in `reviews/<username>/site/`. It is plain files: open `index.html` from disk, or point any web server at that folder. The pages work without JavaScript and load nothing from other sites.

- **Only `site/` is meant to be public.** The folder above it holds the saved data. One `<game>.game.json` per game has everything its page shows, so keep those files if you want to keep your history.
- **Rebuild it** at any time, for example after changing the design: `.venv/bin/python -m chess_review.website rishesmishra`.
- **Take a game off the site** by deleting its `.game.json` file and rebuilding.
- **Opponents' usernames are shown.** The pages ask search engines not to list them.

"Recurring mistakes" counts what was going on in your costliest moves, such as a piece left where it could be taken. Code counts this from the board, not the language model. A move can show several of these, or none, and showing one does not prove it was the reason. The page also shows how often you go wrong by stage of the game and by time left, per 100 moves. Moves played when the game was already lost are left out, because they had too little left to lose. Daily games have no time left in chess.com's data, so they only count towards the stages.

## Review every game automatically

```bash
.venv/bin/python -m chess_review.watch rishesmishra
```

It checks chess.com once a minute, reviews every standard game that ends after its first start, updates the website and then sends you an email. Add `--time-class rapid` to limit it (repeat the option for more than one kind). At start it checks the keys, Stockfish and the mail login, so a wrong setting shows up right away.

- **Without email:** `--no-email` only updates the website. Problems then show up only in the log.
- **Restarts are safe.** Finished games are recorded in `reviews/watch-<username>.json`. Games played while it was off are picked up unless they are older than `--max-age-hours` (default 24).
- **Problems are not silent.** If the model is busy it tries again for a few minutes, then publishes the engine's facts. The page only says that the model was not available; the email says why. If a game cannot be reviewed at all, you get an email saying so. The first time chess.com sends a game or entry it cannot read completely, you get an email about that too. Only the log mentions games it leaves out on purpose: variants, games that ended before the first move, and games that got too old.
- **Outages** send an alert too: after an hour without reaching chess.com you get one email.
- **A duplicate email is possible in two rare cases:** the program is killed between sending an email and recording it, or the connection to Gmail drops before Gmail confirms the message.

## How the explanations stay accurate

Language models misread chess positions when they reason from scratch. So the model is never asked to calculate anything:

1. **Stockfish** scores every position. A move is reviewed when it lowers your expected score by at least 5 points out of 100 (inaccuracy), 10 (mistake) or 15 (blunder). Expected score uses the Lichess win-percentage curve, so going from +6 to +4 doesn't count but going from +1 to −1 does. Thresholds are in `chess_review/facts.py`.
2. **python-chess** computes facts for each reviewed move: pieces the moved piece stopped protecting, pieces left loose, lines your move opened, whether the opponent's best reply is a check, capture or double attack, material and passed pawns at the end of each engine line, king safety (only while the opponent still has attacking pieces), and your clock.
3. **The model** gets the engine lines, the facts and the full piece list, and is told to mention only moves from those lines. Every piece move or capture in its answer is checked against the lines. If it names one that isn't there, the request is retried once, and anything still unverified is flagged on the page.

### Does it work?

`evals/accuracy.py` measures it. The model explains the same real moves twice: once with the computed facts and piece lists, once with only the position and the engine's lines. The rules it has to follow are the same both times. You then mark the texts in random order, without being told which prompt each one came from.

```bash
.venv/bin/python -m evals.accuracy ask rishesmishra    # 30 moves from about 10 to 15 games; two requests per game
# read reviews/accuracy/grade.html, fill in reviews/accuracy/marks.csv, then:
.venv/bin/python -m evals.accuracy score
```

- **If the daily free quota runs out,** run `ask` again the next day to continue. Once you have started marking, the run is closed; use another `--out` folder for a new one.
- **Your marks are the result.** Code also looks for moves outside the lines and pieces on wrong squares, but only as a hint: it misses some mistakes, and a move outside the lines can still be a real threat.
- **The score says how often a difference this large would come up if both prompts were equally good.** It compares whole games, because all texts of a game come from the same answer. Thirty moves can only show a large difference; use `--moves 60` or more to find a smaller one.
- **The clock is left out of both prompts.** Only the facts contain it, so a text that mentions it would give itself away.

## Models and cost

| `--model` | Cost |
|---|---|
| `gemini-helium` (default) | Free tier |
| `gemini-4-hydrogen` | Free tier |
| `claude-opus-5-5` | Paid: $4 per million input tokens, $20 per million output tokens |

- **Free tier:** the daily limit is shown only in [AI Studio](https://aistudio.google.com/rate-limit) and resets at midnight Pacific time. Google uses free-tier prompts to improve its products, so usernames are left out of the prompt.
- **Claude** is never used unless you ask for it. It needs `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`. If it declines a request, the API retries on a fallback model.
- **One request per game**, or two if the first answer names a move outside the engine lines.
- **Reruns are free.** Stockfish picks slightly different moves each time, and an explanation only fits the moves it was written for. So both the engine analysis and the explanation are saved in `./reviews/<username>/` and reused. The model is asked again only if you pass `--refresh`, or use a `--model`, `--seconds` or `--max-moments` you have not used for that game yet.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -t .
```

The tests use stand-ins for chess.com, the model APIs and the mail server, so they never leave this machine and cost nothing.

## Notes

- **Engine results vary slightly between runs.** This matters only for a new analysis; use a larger `--seconds` for steadier results.
- **chess.com caching.** The API may serve cached data, so a game you just finished can take a little while to appear.
- **Fair play.** Only finished games are reviewed. Using an engine during a live game breaks chess.com's rules.
- **Licences.** Stockfish and python-chess are GPL-3.0. That's fine for personal use; it matters only if you distribute this. The piece drawings on the pages come from python-chess and are by Colin M.L. Burnett; the footer credits them.
