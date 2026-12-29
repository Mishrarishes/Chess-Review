import os
import re
import tempfile
import unittest
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path
from unittest import mock

from chess_review import facts, pages, pipeline, website
from tests.helpers import game_record, game_review

EVIL = """<script>alert(1)</script>"'><img src=x onerror=alert(2)>"""
ASSETS = pages.Assets("", "v")


class Page(HTMLParser):
    """Collects what a browser would see, so that text is told apart from markup."""

    VOID = {"meta", "link", "br", "img", "input"}

    def __init__(self, text: str):
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.open: list[str] = []
        self.feed(text)
        self.close()
        assert not self.open, f"never closed: {self.open}"

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_endtag(self, tag):
        assert self.open and self.open.pop() == tag, f"</{tag}> closes something else"

    def values(self, attribute: str) -> list[str]:
        return [attrs[attribute] for _, attrs in self.tags if attribute in attrs]


def all_pages(games) -> dict[str, str]:
    return {
        "index": pages.index_page(games, ASSETS, player="MePlayer"),
        "mistakes": pages.mistakes_page(games, ASSETS, player="MePlayer"),
        **{f"game {i}": pages.game_page(g, ASSETS, player="MePlayer") for i, g in enumerate(games)},
    }


class PagesTest(unittest.TestCase):
    def test_nothing_from_outside_becomes_markup(self):
        game = game_review(words=EVIL, notice=EVIL, black=EVIL, white_result=EVIL, time_class=EVIL, uuid=EVIL,
                           url="javascript:alert(1)")
        game.review.summary = game.review.model = EVIL
        moment = game.analysis.moments[0]
        moment.facts, moment.alternatives, moment.best_line, moment.refutation_line = [EVIL], [EVIL], EVIL, EVIL
        game.review.explanations[0].headline = game.review.explanations[0].lesson = EVIL
        game.review.explanations[0].unverified_moves = [EVIL]
        for name, text in all_pages([game]).items():
            with self.subTest(name):
                page = Page(text)
                self.assertEqual([a.get("src") for t, a in page.tags if t == "script"], ["app.js?v=v"])
                self.assertNotIn("img", [t for t, _ in page.tags])
                self.assertFalse([a for _, attrs in page.tags for a in attrs if a.startswith("on")])
                self.assertFalse([h for h in page.values("href") if h.lower().startswith("javascript")])

    def test_pages_load_nothing_from_other_sites(self):
        for name, text in all_pages([game_review()]).items():
            with self.subTest(name):
                page = Page(text)
                loaded = [a.get("src") or a.get("href") for t, a in page.tags if t in ("script", "link", "img", "iframe")]
                self.assertEqual(sorted(loaded), ["app.js?v=v", "data:,", "style.css?v=v"])
                self.assertNotIn("url(", text)

    def test_links_between_pages_have_a_target(self):
        games = [game_review(f"uuid-{i}", moments=2, themes=("loose_piece", "missed_mate")) for i in range(3)]
        index, mistakes, *rest = map(Page, all_pages(games).values())
        places = {f"games/uuid-{i}.html": set(page.values("id")) for i, page in enumerate(rest)}
        for page in (index, mistakes):
            for href in page.values("href"):
                if href.startswith("games/"):
                    name, _, anchor = href.partition("#")
                    self.assertTrue(name in places and (not anchor or anchor in places[name]), href)
        for page in rest:
            for href in page.values("href"):
                if href.startswith("#"):
                    self.assertIn(href[1:], page.values("id"))
                if href.startswith("../mistakes.html#"):
                    self.assertIn(href.partition("#")[2], mistakes.values("id"))

    def test_every_theme_and_label_has_a_text(self):
        self.assertEqual(set(pages.THEMES), set(facts.THEMES))
        self.assertEqual(set(pages.SIGNS), set(facts.PLURALS))
        self.assertLessEqual(pipeline.DRAW_RESULTS, set(pages.ENDINGS))

    def test_a_game_without_explanations_shows_the_facts(self):
        text = pages.game_page(game_review(explained=False, notice="No model <today>"), ASSETS, player="MePlayer")
        self.assertIn("Your opponent&#x27;s best reply is Nf6.", text)
        self.assertIn("No model &lt;today&gt;", text)
        self.assertNotIn("The model left this move out", text)

    def test_moves_the_model_left_out_are_marked(self):
        game = game_review(moments=2)
        del game.review.explanations[2]
        self.assertEqual(pages.game_page(game, ASSETS, player="MePlayer").count("The model left this move out."), 1)

    def test_moves_that_are_counted_but_not_shown_are_mentioned(self):
        game = game_review(moments=3)
        del game.analysis.moments[1:]
        self.assertIn("Only the 1 costliest of these 3 moves", pages.game_page(game, ASSETS, player="MePlayer"))
        self.assertNotIn("costliest of these", pages.game_page(game_review(moments=3), ASSETS, player="MePlayer"))

    def test_move_numbers_of_a_game_from_another_position(self):
        game = game_review()
        game.analysis.start = 11  # Black to move, move 6
        text = pages.game_page(game, ASSETS, player="MePlayer")
        self.assertIn('data-points="Start: 50%|6... f3: 50%|7. e5: 50%|', text)

    def test_a_graph_that_does_not_fit_the_moves_is_not_drawn(self):
        game = game_review()
        game.analysis.curve.pop()
        text = pages.game_page(game, ASSETS, player="MePlayer")
        self.assertIn("There is no graph for this game", text)
        self.assertNotIn("data-points", text)

    def test_empty_and_unusual_games(self):
        clean = game_review(moments=0, explained=False, end_time=0, white_rating=None, time_control="1/86400")
        for name, text in (all_pages([clean]) | {f"no games: {k}": v for k, v in all_pages([]).items()}).items():
            with self.subTest(name):
                Page(text)
        self.assertIn("date unknown", pages.index_page([clean], ASSETS, player="MePlayer"))
        self.assertIn("No games reviewed yet", pages.index_page([], ASSETS, player="MePlayer"))


class MistakesTest(unittest.TestCase):
    def game(self, *moves: facts.PlayedMove):
        game = game_review(moments=0, explained=False)
        game.analysis.moves = list(moves)
        return game

    def move(self, label=None, phase="opening", clock=100.0, before=50.0):
        return facts.PlayedMove(0, before, before, label, phase, clock)

    def bars(self, *games) -> dict[str, tuple[str, str]]:
        text = pages.mistakes_page(list(games), ASSETS, player="MePlayer")
        found = re.findall(r'<p class="name">([^<]+?)(?: <span class="muted">([^<]*)</span>)?</p>\n<div class="track">.*?<b>([^<]*)</b>', text)
        return {name: (value, note) for name, note, value in found}

    def test_rates_count_mistakes_and_blunders_against_all_moves(self):
        bars = self.bars(self.game(self.move("blunder"), self.move("mistake"), self.move("inaccuracy"), self.move(),
                                   *[self.move(phase="endgame", clock=5)] * 60))
        self.assertEqual(bars["Opening"], ("50.0", "only 4 moves"))
        self.assertEqual(bars["Endgame"], ("0.0", "60 moves"))
        self.assertNotIn("Middlegame", bars)
        self.assertEqual(bars["1 to 3 minutes left"], ("50.0", "only 4 moves"))
        self.assertEqual(bars["Under 20 seconds left"], ("0.0", "60 moves"))

    def test_moves_that_could_not_be_mistakes_are_left_out(self):
        bars = self.bars(self.game(self.move("blunder"), self.move(before=9.9), self.move(before=10.0)))
        self.assertEqual(bars["Opening"], ("50.0", "only 2 moves"))

    def test_moves_without_a_clock_are_reported(self):
        text = pages.mistakes_page([self.game(self.move(), self.move(clock=None))], ASSETS, player="MePlayer")
        self.assertIn("Left out for lack of a clock time: 1.", text)
        text = pages.mistakes_page([self.game(self.move(clock=None))], ASSETS, player="MePlayer")
        self.assertIn("None of these games has clock times", text)

    def test_themes_are_counted_per_move_and_ties_name_no_winner(self):
        games = [game_review("a", moments=2, themes=("loose_piece", "missed_mate")), game_review("b", themes=("loose_piece",)),
                 game_review("c", themes=())]
        text = pages.mistakes_page(games, ASSETS, player="MePlayer")
        self.assertEqual(self.bars(*games)["Left something that could be taken"][0], "3")
        self.assertIn("in 3 of 4 reviewed moves", text)
        self.assertIn("1 of the 4 reviewed moves showed none", text)
        self.assertIn("Only 3 games so far", text)
        self.assertNotIn("Most common", pages.mistakes_page(games[:1], ASSETS, player="MePlayer"))


class BuildTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.folder = self.out / "meplayer"
        self.site = self.folder / "site"

    def save(self, uuid: str, **kwargs) -> pipeline.GameReview:
        game = game_review(uuid, **kwargs)
        pipeline._write(pipeline.game_path(self.folder, game.record), game.to_dict())
        return game

    def files(self) -> set[str]:
        return {str(path.relative_to(self.site)) for path in self.site.rglob("*") if path.is_file()}

    def test_writes_only_public_files_newest_game_first(self):
        self.save("old", end_time=1_000_000)
        self.save("new", end_time=2_000_000)
        self.assertEqual(website.build(self.out, "MePlayer"), self.site / "index.html")
        self.assertEqual(self.files(), {"index.html", "mistakes.html", "style.css", "app.js", "games/old.html", "games/new.html"})
        index = (self.site / "index.html").read_text()
        self.save("undated", end_time=None)
        website.build(self.out, "MePlayer")
        self.assertIn("date unknown", (self.site / "index.html").read_text())
        self.assertLess(index.index('<h3><a href="games/new.html"'), index.index('<h3><a href="games/old.html"'))

    def test_a_new_game_updates_the_lists_but_not_the_other_pages(self):
        self.save("a")
        website.build(self.out, "meplayer")
        old = self.site / "games" / "a.html"
        old.write_text("untouched")
        game = self.save("b")
        self.assertEqual(website.build(self.out, "meplayer", game.record), self.site / "games" / "b.html")
        self.assertEqual(old.read_text(), "untouched")
        for name in ("index.html", "mistakes.html"):
            self.assertIn("games/b.html", (self.site / name).read_text())

    def test_a_removed_game_disappears_and_a_damaged_one_is_reported(self):
        for name in ("gone", "damaged", "fine"):
            self.save(name)
        website.build(self.out, "meplayer")
        (self.folder / "gone.game.json").unlink()
        (self.folder / "damaged.game.json").write_text("{")
        with self.assertLogs("chess_review", "WARNING"):
            website.build(self.out, "meplayer")
        self.assertEqual({f for f in self.files() if f.startswith("games/")}, {"games/damaged.html", "games/fine.html"})
        index = (self.site / "index.html").read_text()
        self.assertIn("1 saved game could not be read", index)
        self.assertNotIn("gone", index)

    def test_one_game_that_cannot_be_shown_does_not_block_the_others(self):
        self.save("fine")
        for number, odd in enumerate(({"end_time": 1_790_000_000_000}, {"themes": ("renamed",)}, {"url": None})):
            self.save(f"odd-{number}", **odd)
        new = self.save("new")
        for _ in range(2):
            with self.assertLogs("chess_review", "ERROR"):
                self.assertEqual(website.build(self.out, "meplayer", new.record), self.site / "games" / "new.html")
        self.assertEqual({f for f in self.files() if f.startswith("games/")}, {"games/fine.html", "games/new.html"})
        for name in ("index.html", "mistakes.html"):
            text = (self.site / name).read_text()
            self.assertIn("games/fine.html", text)
            self.assertNotIn("odd-", text)
        self.assertIn("3 saved games could not be read", (self.site / "index.html").read_text())
        with self.assertLogs("chess_review", "ERROR"), self.assertRaises(website.SiteError):
            website.build(self.out, "meplayer", game_record("odd-1"))

    def test_a_game_whose_page_exists_but_no_longer_fits_the_lists(self):
        self.save("fine")
        self.save("old")
        website.build(self.out, "meplayer")
        self.save("old", themes=("renamed",))
        new = self.save("new")
        with self.assertLogs("chess_review", "ERROR"):
            website.build(self.out, "meplayer", new.record)
        self.assertNotIn("games/old.html", (self.site / "mistakes.html").read_text())

    def test_pages_that_were_never_written_are_added(self):
        # For example when the program was killed between saving a review and building the site.
        self.save("a")
        new = self.save("b")
        website.build(self.out, "meplayer", new.record)
        self.assertLessEqual({"games/a.html", "games/b.html"}, self.files())

    def test_an_unreadable_new_game_is_an_error(self):
        self.save("fine")
        (self.folder / "bad.game.json").write_text("{")
        with self.assertLogs("chess_review", "WARNING"), self.assertRaises(website.SiteError):
            website.build(self.out, "meplayer", game_record("bad"))

    def test_no_reviews_yet(self):
        with self.assertRaises(website.SiteError):
            website.build(self.out, "nobody")
        with mock.patch("sys.stderr"):
            self.assertEqual(website.main(["nobody", "--out", str(self.out)]), 1)

    def test_another_players_games_stay_off_the_site(self):
        self.save("mine")
        other = replace(game_review("theirs"), record=game_record("theirs", username="them"))
        pipeline._write(pipeline.game_path(self.out / "them", other.record), other.to_dict())
        website.build(self.out, "meplayer")
        self.assertNotIn("theirs", (self.site / "index.html").read_text())


class SiteUrlTest(unittest.TestCase):
    def url(self, value: str, owner: str = "MePlayer") -> str | None:
        with mock.patch.dict(os.environ, {"SITE_URL": value, "CHESSCOM_USERNAME": owner}):
            return website.site_url("meplayer")

    def test_usable_and_missing(self):
        self.assertEqual(self.url(" https://chess.example.com/ "), "https://chess.example.com")
        self.assertEqual(self.url("https://example.com/chess/"), "https://example.com/chess")
        self.assertIsNone(self.url(""))
        self.assertEqual(website.game_link("https://chess.example.com", game_review("a b")), "https://chess.example.com/games/a_b.html")

    def test_the_address_belongs_to_one_player(self):
        with self.assertLogs("chess_review", "WARNING"):
            self.assertIsNone(self.url("https://chess.example.com", owner="other"))
        with self.assertRaisesRegex(website.SiteError, "CHESSCOM_USERNAME"):
            self.url("https://chess.example.com", owner="")
        self.assertIsNone(self.url("", owner=""))

    def test_malformed(self):
        for bad in ("https://:secret@example.com", "chess.example.com", "ftp://example.com", "https://", "https://me:secret@example.com", "https://example.com?x=1",
                    "https://example.com/#a", "https://exa mple.com", "https://example.com:99999", "https://[bad", "javascript:alert(1)"):
            with self.subTest(bad), self.assertRaises(website.SiteError) as caught:
                self.url(bad)
            self.assertNotIn("secret", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
