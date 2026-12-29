import unittest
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

    def test_invalid_username(self):
        with self.assertRaises(ValueError):
            fetch.find_game("bad name; rm -rf")

    def test_refuses_urls_outside_the_api(self):
        with self.assertRaises(fetch.FetchError):
            fetch._get_json("https://evil.example/pub/player/me")


if __name__ == "__main__":
    unittest.main()
