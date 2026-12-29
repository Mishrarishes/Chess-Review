import email.message
import http.client
import io
import unittest
import urllib.error
import urllib.request
from unittest import mock

from chess_review import fetch

ARCHIVES = {
    "archives": [
        "https://api.chess.com/pub/player/meplayer/games/2026/10",
        "https://api.chess.com/pub/player/meplayer/games/2026/11",
    ]
}


def game(game_id, time_class, end_time, rules="chess"):
    return {
        "url": f"https://www.chess.com/game/live/{game_id}",
        "uuid": f"uuid-{game_id}",
        "pgn": "1. e4 e5",
        "end_time": end_time,
        "time_class": time_class,
        "time_control": "600",
        "rules": rules,
        "white": {"username": "MePlayer", "rating": 1500, "result": "win"},
        "black": {"username": "them", "rating": 1490, "result": "resigned"},
    }


class FindGameTest(unittest.TestCase):
    def fake_api(self, months):
        def get(url):
            if url.endswith("/archives"):
                return ARCHIVES
            return {"games": months[url.rsplit("/", 1)[-1]]}

        return mock.patch.object(fetch, "_get_json", side_effect=get)

    def test_latest_rapid_game_skips_other_time_classes_and_variants(self):
        months = {"10": [], "11": [game(1, "rapid", 100), game(2, "blitz", 300), game(3, "rapid", 200, rules="chess960")]}
        with self.fake_api(months):
            self.assertEqual(fetch.find_game("meplayer").uuid, "uuid-1")

    def test_falls_back_to_previous_month(self):
        months = {"10": [game(4, "rapid", 50)], "11": [game(5, "blitz", 60)]}
        with self.fake_api(months):
            self.assertEqual(fetch.find_game("meplayer").uuid, "uuid-4")

    def test_specific_game_by_url(self):
        months = {"10": [game(6, "blitz", 10)], "11": [game(7, "rapid", 20)]}
        with self.fake_api(months):
            found = fetch.find_game("meplayer", game_url="https://www.chess.com/analysis/game/live/6?tab=review")
            self.assertEqual(found.uuid, "uuid-6")
            self.assertTrue(found.user_is_white)

    def test_a_game_that_ended_before_the_first_move_is_passed_over(self):
        empty = game(9, "rapid", 900) | {"pgn": '[Event "x"]\n[Date "2026.12.28"]\n\n1/2-1/2'}
        self.assertFalse(fetch.has_moves(empty))
        self.assertFalse(fetch.has_moves({"pgn": None}))
        archives = {"archives": [fetch.API_ROOT + "me/games/2026/12"]}
        with mock.patch.object(fetch, "_get_json", side_effect=[archives, {"games": [game(1, "rapid", 100), empty]}]):
            self.assertEqual(fetch.find_game("meplayer").uuid, "uuid-1")

    def test_moves_that_cannot_be_read_are_never_passed_over_in_silence(self):
        # python-chess reads the first one as a game without moves, the second as a game of one move and "Sf3" as f3.
        for pgn in ("1. P-K4 P-K4 2. N-KB3", "1. e4 P-K4 2. N-KB3", "1. e4 e5 2. Sf3 *", "1. e4 e5 2. Ke5 Nc6", "1. e4 e5 (1... c5)",
                    "1. e4 e5\n\n2. Nf3 Nc6"):  # the library takes the empty line for the end of the game
            with self.subTest(pgn), self.assertRaisesRegex(fetch.FetchError, "cannot be read"):
                fetch.has_moves({"pgn": pgn})
        months = {"10": [], "11": [game(1, "rapid", 100), game(2, "rapid", 200) | {"pgn": "1. P-K4"}]}
        with self.fake_api(months), self.assertRaisesRegex(fetch.FetchError, "live/2: .*cannot be read"):
            fetch.find_game("meplayer")

    def test_the_last_position_has_to_match(self):
        final = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R"
        pgn = '[CurrentPosition "{} {} KQkq - 1 2"]\n\n{}'
        self.assertTrue(fetch.has_moves({"pgn": pgn.format(final, "b", "1. e4 e5 2. Nf3 1-0")}))
        for position, turn, moves in ((final, "b", "1. e4 e5"), (final, "b", ""), (final, "w", "1. e4 e5 2. Nf3 1-0")):
            with self.subTest(moves, turn=turn), self.assertRaisesRegex(fetch.FetchError, "last position"):
                fetch.has_moves({"pgn": pgn.format(position, turn, moves)})

    def test_a_starting_position_that_cannot_be_read_is_a_fetch_error(self):
        with self.assertRaises(fetch.FetchError):
            fetch.has_moves({"pgn": '[SetUp "1"]\n[FEN "8/8 w"]\n\n1. e4 1-0'})

    def test_everything_chess_com_writes_between_the_moves_is_understood(self):
        headers = '[Event "Live; [Chess] {x}"]\n[Link "https://www.chess.com/game/live/1"]\n[Result "1-0"]\n\n'
        moves = (
            "1. e4 {[%clk 0:09:59.9]} 1... e5 {[%clk 0:09:58]} 2. Nf3! $1 Nc6 3. Bc4 Bc5?? 4. O-O Nf6 5. d4 exd4 6. e5 d5 "
            "7. exd6 O-O 8. dxc7 d3 9. cxd8=Q+ !? 1-0"
        )
        for end in ("", "\n"):
            self.assertEqual(sum(1 for _ in fetch.read_game(headers + moves + end).mainline_moves()), 17)
        for result in ("1-0", "0-1", "1/2-1/2", "*"):
            self.assertFalse(fetch.has_moves({"pgn": headers + result}))

    def test_a_game_without_an_address_is_still_a_game(self):
        self.assertEqual(fetch.to_record(game(1, "rapid", 100) | {"url": None}, "meplayer").url, "")

    def test_a_game_asked_for_by_address_can_be_old(self):
        months = [fetch.API_ROOT + f"me/games/2026/{m:02d}" for m in range(1, 9)]
        pages = [{"archives": months}, *[{"games": []}] * 7, {"games": [game(1, "rapid", 100)]}]
        with mock.patch.object(fetch, "_get_json", side_effect=pages):
            self.assertEqual(fetch.find_game("meplayer", game_url=game(1, "rapid", 100)["url"]).uuid, "uuid-1")

    def test_invalid_username(self):
        with self.assertRaises(ValueError):
            fetch.find_game("bad name; rm -rf")

    def test_refuses_urls_outside_the_api(self):
        with self.assertRaises(fetch.FetchError):
            fetch._get_json("https://evil.example/pub/player/me")


class FetchMonthTest(unittest.TestCase):
    def fetch(self, result, etag=None):
        with mock.patch.object(urllib.request, "urlopen", side_effect=[result]) as urlopen:
            try:
                return fetch.fetch_month("MePlayer", 2026, 1, etag)
            finally:
                self.request = urlopen.call_args.args[0]

    def reply(self, body: bytes):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = body
        response.headers = email.message.Message()
        response.headers["ETag"] = 'W/"new"'
        return response

    def test_returns_games_and_etag(self):
        self.assertEqual(self.fetch(self.reply(b'{"games": [1]}')), ([1], 'W/"new"'))
        self.assertTrue(self.request.full_url.endswith("/pub/player/meplayer/games/2026/01"))

    def test_unchanged_month(self):
        not_modified = urllib.error.HTTPError("u", 304, "Not Modified", {}, io.BytesIO())
        self.assertEqual(self.fetch(not_modified, 'W/"old"'), (None, 'W/"old"'))
        self.assertEqual(self.request.get_header("If-none-match"), 'W/"old"')

    def test_every_kind_of_failure_is_a_fetch_error(self):
        for failure in (
            urllib.error.HTTPError("u", 403, "Forbidden", {}, io.BytesIO()), urllib.error.URLError("no network"),
            TimeoutError(), ConnectionResetError(), http.client.IncompleteRead(b""),
            self.reply(b"<html>"), self.reply(b"{}"), self.reply(b"[]"),
        ):
            with self.subTest(failure=failure), self.assertRaises(fetch.FetchError):
                self.fetch(failure)


if __name__ == "__main__":
    unittest.main()
