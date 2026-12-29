import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import chess

from chess_review import explain, facts, pipeline
from chess_review.fetch import FetchError
from chess_review.models import ExplainError
from tests.helpers import analysed_plies, game_record, record

ANSWER = {
    "moments": [{"ply": 0, "headline": "Loose pawn", "why_played_move_is_worse": "Nxe5 wins it.",
                 "idea_behind_better_move": "Stay on f3.", "lesson": "Check what a piece guards."}],
    "summary": "One lapse.",
}


class MomentStorageTest(unittest.TestCase):
    def test_moments_survive_a_round_trip_through_json(self):
        moment = facts.build_moment(record("4k3/8/2n5/4P3/8/5N2/8/4K3 w - - 0 1", "f3g5", "e1e2", "c6e5"), chess.WHITE, "blunder")
        self.assertEqual(facts.CriticalMoment.from_dict(json.loads(json.dumps(moment.to_dict()))), moment)


class ReviewGameTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = pipeline.Settings(out=Path(folder.name), model="gemini-helium")
        self.engine = self.patch(pipeline, "analyse_game", side_effect=analysed_plies)
        self.model = self.patch(explain, "_call", return_value=(ANSWER, 10, 5))

    def patch(self, target, name, **kwargs):
        patcher = mock.patch.object(target, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def review(self, **changes):
        return pipeline.review_game(game_record(), replace(self.settings, **changes))

    def calls(self):
        return self.engine.call_count, self.model.call_count

    def test_a_rerun_uses_neither_the_engine_nor_the_model(self):
        first, second = self.review(), self.review()
        self.assertEqual(self.calls(), (1, 1))
        self.assertEqual(first.review, second.review)
        self.assertEqual(first, second)

    def test_a_rerun_stays_free_when_the_engine_would_now_pick_other_moves(self):
        # The old code compared the picked moves of two separate engine runs, and paid again when they differed.
        self.review()
        self.engine.side_effect = lambda *a, **k: [replace(analysed_plies(*a)[0], ply=2)]
        self.review()
        self.assertEqual(self.calls(), (1, 1))

    def test_a_failed_model_call_does_not_repeat_the_engine_run(self):
        self.model.side_effect = [ExplainError("busy", retryable=True), (ANSWER, 1, 1)]
        with self.assertRaises(ExplainError):
            self.review()
        self.review()
        self.assertEqual(self.calls(), (1, 2))

    def test_another_model_gets_its_own_answer_for_the_same_moves(self):
        self.review()
        self.review(model="gemini-4-hydrogen")
        self.review()
        self.review(model="gemini-4-hydrogen")
        self.assertEqual(self.calls(), (1, 2))

    def test_only_settings_that_change_the_moves_cause_a_new_analysis(self):
        self.review()
        self.review(threads=2, hash_mb=64)
        self.assertEqual(self.calls(), (1, 1))
        self.review(seconds=1.5)
        self.assertEqual(self.calls(), (2, 2))
        self.review(max_moments=3)
        self.assertEqual(self.calls(), (3, 3))

    def saved(self, kind: str) -> Path:
        path, = self.settings.out.glob(f"*/*.{kind}.json")
        return path

    def test_everything_a_page_needs_is_saved_and_can_be_read_back(self):
        self.assertEqual(pipeline.load_game(self.path()), None)
        for settings in ({"model": None}, {}):
            with self.subTest(settings):
                result = self.review(**settings)
                self.assertEqual(pipeline.load_game(self.path()), result)

    def path(self) -> Path:
        return pipeline.game_path(pipeline.player_folder(self.settings.out, "MePlayer"), game_record())

    def test_both_players_of_a_game_get_their_own_review(self):
        # Files used to be named after the game alone, so the second player was shown the first one's mistakes.
        self.review()
        other = pipeline.review_game(game_record(username="them"), self.settings)
        self.assertEqual(self.engine.call_count, 2)
        self.assertEqual((other.pov, self.engine.call_args.args[1]), (chess.BLACK, chess.BLACK))
        self.assertEqual(pipeline.load_game(self.path()).pov, chess.WHITE)

    def test_a_run_without_the_model_keeps_an_explained_page(self):
        explained = self.review()
        for options in ({}, {"seconds": 0.2, "max_moments": 2}):
            # What is returned ends up in the email, so it must be what the page shows.
            self.assertEqual(self.review(model=None, **options), explained)
            self.assertEqual(pipeline.load_game(self.path()), explained)
        self.review(model=None, refresh=True)
        self.assertIsNone(pipeline.load_game(self.path()).review)

    def test_files_from_another_version_are_not_used(self):
        self.review()
        data = pipeline._load(self.path())
        pipeline._write(self.path(), data | {"format": 1})
        with self.assertLogs("chess_review", "WARNING"):
            self.assertIsNone(pipeline.load_game(self.path()))
        for odd in ([], "text", {"format": pipeline.ANALYSIS_FORMAT}, data | {"record": None}, data | {"analysis": []}):
            pipeline._write(self.path(), odd)
            with self.subTest(str(odd)[:40]), self.assertLogs("chess_review", "WARNING"):
                self.assertIsNone(pipeline.load_game(self.path()))

    def test_files_that_lack_something_are_redone_instead_of_crashing(self):
        # Files saved before the start position was added made every later run of that game end in a KeyError.
        self.review()
        for kind, field in (("analysis", "start"), ("analysis", "moments"), ("review", "review"), ("review", "moves")):
            data = pipeline._load(self.saved(kind))
            pipeline._write(self.saved(kind), {name: value for name, value in data.items() if name != field})
            with self.subTest(kind=kind, field=field), self.assertLogs("chess_review", "WARNING"):
                self.assertEqual(self.review().review.summary, "One lapse.")
            self.assertEqual(pipeline._load(self.saved(kind)), data)

    def test_an_answer_that_cannot_be_kept_for_later_is_still_used(self):
        full = OSError("disk full")
        with mock.patch.object(pipeline, "write_atomic", side_effect=[full, full, None]), self.assertLogs("chess_review", "WARNING"):
            self.assertEqual(self.review().review.summary, "One lapse.")
        self.assertEqual(self.calls(), (1, 1))

    def test_a_page_that_cannot_be_saved_is_an_error(self):
        # Going on would send a link to a page that does not exist.
        with mock.patch.object(pipeline, "write_atomic", side_effect=[None, None, OSError("disk full")]):
            with self.assertRaises(OSError):
                self.review()

    def test_trying_other_settings_does_not_undo_earlier_work(self):
        self.review()
        self.review(model=None, seconds=1.5)
        self.review()
        self.assertEqual(self.calls(), (2, 1))

    def test_an_explanation_is_not_reused_for_a_different_better_move(self):
        self.review()
        other_best = record("4k3/8/2n5/4P3/8/5N2/8/4K3 w - - 0 1", "f3g5", "e1f1", "c6e5")
        self.engine.side_effect = lambda *a, **k: [other_best]
        self.review(model=None, refresh=True)
        self.review()
        self.assertEqual(self.calls(), (2, 2))

    def test_refresh_starts_over(self):
        self.review()
        self.review(refresh=True)
        self.assertEqual(self.calls(), (2, 2))

    def test_damaged_or_edited_files_are_reported_and_redone(self):
        self.review()
        for kind, step in (("analysis", 0), ("review", 1)):
            path = self.saved(kind)
            good = path.read_text()
            for text in ("", "{", "[]", "null", "{}", "[" * 100_000, good[:-20], good.replace("0", "1", 1),
                         good.replace("Loose", "Lost") if step else good.replace("Ng5", "Ng6")):
                path.write_text(text)
                before = self.calls()
                with self.subTest(kind=kind, text=text[:20]), self.assertLogs("chess_review", "WARNING"):
                    self.assertEqual(self.review().review.summary, "One lapse.")
                self.assertEqual(self.calls()[step], before[step] + 1)

    def test_a_move_that_cannot_be_read_is_an_error(self):
        # The library stops at that move, and the rest of the game would be missing without a word.
        with self.assertRaisesRegex(FetchError, "cannot be read"):
            pipeline.review_game(game_record(pgn="1. e4 e5 2. Ke5 Nc6 3. Nf3 *"), self.settings)
        self.engine.assert_not_called()

    def test_the_starting_move_number_is_kept(self):
        self.assertEqual(self.review().analysis.start, 0)
        late = record("4k3/8/2n5/4P3/8/5N2/8/4K3 w - - 0 6", "f3g5", "e1e2", "c6e5")
        self.engine.side_effect = lambda *a, **k: [late]
        self.review(refresh=True)
        self.assertEqual(pipeline.load_game(self.path()).analysis.start, 10)

    def test_results(self):
        for mine, theirs, kind, text in (
            ("win", "resigned", "won", "you won (resigned)"), ("timeout", "win", "lost", "you lost (timeout)"),
            ("repetition", "repetition", "draw", "draw (repetition)"),
            ("something new", "something new", "unknown", "unknown result (something new)"),
        ):
            with self.subTest(mine):
                game = game_record(white_result=mine, black_result=theirs)
                self.assertEqual((pipeline.outcome(game)[0], pipeline.game_context(game).result), (kind, text))


if __name__ == "__main__":
    unittest.main()
