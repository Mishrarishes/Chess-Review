import io
import itertools
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest import mock

import chess

from chess_review import explain, facts, models, pipeline
from chess_review.models import Answer, ExplainError, UnusableAnswer
from evals import accuracy
from tests.helpers import game_record, record
from tests.test_fetch import game as fetched_game

CTX = explain.GameContext("me", "white", 1500, "them", 1490, "10 min rapid", "you lost (resigned)")


def moment(ply=0) -> facts.CriticalMoment:
    rec = record("4k3/8/2n5/4P3/8/5N2/8/4K3 w - - 0 1", "f3g5", "e1e2 e8e7 f3d4", "c6e5 g5e4")
    data = facts.build_moment(rec, chess.WHITE, "blunder").to_dict()
    return facts.CriticalMoment.from_dict(data | {"ply": ply})


class PromptTest(unittest.TestCase):
    def test_the_only_difference_is_what_code_computed(self):
        system, prompt = accuracy.prompts("facts", [moment(), moment(4)], CTX)
        self.assertEqual(prompt, explain.build_prompt([moment(), moment(4)], CTX))
        self.assertEqual(system, explain.SYSTEM_PROMPT.replace(accuracy.CLOCK_RULE, ""))
        bare_system, bare = accuracy.prompts("engine only", [moment(), moment(4)], CTX)
        gone = [line for line in prompt.split("\n") if line not in bare.split("\n")]
        self.assertTrue(all(line.startswith(accuracy.COMPUTED) for line in gone))
        self.assertIn("- Your knight on f3 was protecting", "\n".join(gone))
        for word in ("chess library", "Student's pieces", "protecting"):
            self.assertNotIn(word, bare)
        for word in ("facts", "piece list", "list of pieces", "clock"):
            self.assertNotIn(word, bare_system)
        for kept in ("Engine line:", "FEN", "winning chance", "## Moment 2 (ply 4)"):
            self.assertIn(kept, bare)

    def test_both_prompts_get_the_same_rules(self):
        rules = [accuracy.prompts(arm, [moment()], CTX)[0].split("\n") for arm in accuracy.ARMS]
        self.assertEqual(len(rules[0]), len(rules[1]))
        self.assertTrue(any("check the piece list before saying where a piece is" in rule for rule in rules[0]))
        self.assertTrue(any("check the position before saying where a piece is" in rule for rule in rules[1]))

    def test_neither_prompt_mentions_the_clock(self):
        # Only the facts have it, so a text about time trouble would tell the marker which prompt it came from.
        timed = replace(moment(), facts=[*moment().facts, "You spent 2s on this move and had 0:09 left."])
        self.assertIn("0:09", explain.build_prompt([timed], CTX))
        for arm in accuracy.ARMS:
            for text in accuracy.prompts(arm, [timed], CTX):
                self.assertNotRegex(text, "0:09|clock|You spent")

    def test_changed_instructions_are_noticed(self):
        with mock.patch.object(explain, "SYSTEM_PROMPT", "something else"), self.assertRaises(ValueError):
            accuracy.prompts("engine only", [moment()], CTX)


class ClaimTest(unittest.TestCase):
    def test_pieces_are_checked_against_every_position_shown(self):
        for text, wrong in (
            ("your knight on f3 guards your pawn on e5", []),
            ("the knight on e4", []),  # it gets there in the line after the move
            ("your king on e2, your knight on d4", []),  # in the best line
            ("their knight on c6, the opponent's knight on e5, your opponent’s king on e7", []),
            ("your bishop on f3", ["your bishop on f3"]),
            ("your knight on c6", ["your knight on c6"]),  # it is the opponent's
            ("your opponent's knight on f3", ["your opponent's knight on f3"]),
            ("Your loose rook on a1 and the f3-knight and the e5 pawn", ["Your loose rook on a1"]),
            ("the g7 pawn", ["g7 pawn"]),
            ("control of e5, a rook on an open file", []),
            ("Your knight stands on f3 and your king is still on e1", []),
            ("Your queen is on h5", ["Your queen is on h5"]),
            ("the knight sitting on d5", ["knight sitting on d5"]),
            ("Your bishop at b2", ["Your bishop at b2"]),
            ("your knights on f3 and c3", ["your knights on f3 and c3"]),
            ("White's knight on f3, Black's knight on c6, the enemy king on e8", []),
            ("White's knight on c6", ["White's knight on c6"]),
            ("the black knight on f3", ["black knight on f3"]),
            ("The enemy knight on f3", ["enemy knight on f3"]),
            ("Your very active knight on c6", ["Your very active knight on c6"]),
            ("your king and the knight on c6", []),  # "your" belongs to the king
        ):
            with self.subTest(text):
                self.assertEqual(accuracy.misplaced_pieces(text, moment()), wrong)

    def test_sentences_that_do_not_place_a_piece_are_left_alone(self):
        for text in (
            "prepare the d4 pawn break", "the d5 pawn push", "You have no bishop on e3 to blunt it", "no longer a pawn on d2",
            "Without a pawn on g6", "A knight on f5 would be very strong", "you don't have a rook on d1",
        ):
            with self.subTest(text):
                self.assertEqual(accuracy.misplaced_pieces(text, moment()), [])

    def test_a_repeated_mistake_counts_once(self):
        text = "Your knight on d5 is strong. Keep your knight on d5, since the knight on d5 (the d5 knight) helps. Your rook on a1."
        self.assertEqual(len(accuracy.misplaced_pieces(text, moment())), 2)


class ScoreTest(unittest.TestCase):
    def test_by_chance_counts_every_way_the_games_could_have_gone(self):
        self.assertEqual(accuracy.by_chance([1, -1]), 1.0)
        self.assertEqual(accuracy.by_chance([0, 0]), 1.0)
        self.assertAlmostEqual(accuracy.by_chance([1] * 10), 2 / 1024)
        self.assertAlmostEqual(accuracy.by_chance([1] * 9 + [-1]), 22 / 1024)
        games = [3, -1, 2, 0, 1]
        by_hand = [abs(sum(g * way for g, way in zip(games, ways))) >= 5 for ways in itertools.product((1, -1), repeat=5)]
        self.assertAlmostEqual(accuracy.by_chance(games), sum(by_hand) / 32)

    def test_only_complete_pairs_are_compared(self):
        found = {("a", 1): {"facts": 0, "engine only": 2}, ("a", 2): {"facts": 1, "engine only": 0}, ("b", 1): {"facts": 5}}
        text = accuracy.compare("t", "wrong", found)
        self.assertIn("(2 moves from 1 games)", text)
        self.assertIn("facts        1 of 2 texts have a wrong claim (1 in total)", text)
        self.assertIn("better for 1 moves, worse for 1, equal for 0", text)
        self.assertIn("proves nothing yet", text)
        self.assertIn("nothing to compare", accuracy.compare("t", "wrong", {("b", 1): {"facts": 5}}))

    def test_many_moves_of_few_games_prove_little(self):
        def compare(moves: int, games: int) -> str:
            return accuracy.compare("t", "wrong", {(g, m): {"facts": 0, "engine only": 1} for g in range(games) for m in range(moves)})
        self.assertIn("in 25.0% of such tests, so this proves nothing yet", compare(10, 3))
        self.assertIn("in 0.2% of such tests", compare(3, 10))
        self.assertNotIn("proves nothing", compare(3, 10))
        self.assertIn("in less than 0.1% of such tests", compare(1, 30))


class RunTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        analysis = pipeline.Analysis([moment(0), moment(2)], [], [], [])
        games = [game_record(f"uuid-{i}") for i in range(4)]
        self.calls: list[str] = []
        for patcher in (
            mock.patch.object(accuracy, "recent_games", return_value=games),
            mock.patch.object(accuracy, "prepare", return_value=(CTX, analysis)),
            mock.patch.object(accuracy, "missing_credentials", return_value=None),
            mock.patch.object(accuracy.cli, "setup_logging"),
            mock.patch.object(models, "ask", side_effect=self.ask),
            mock.patch.object(accuracy.time, "sleep", side_effect=self.wait),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.quota = 99
        self.waits: list[int] = []
        self.left_out: dict[str, tuple[int, ...]] = {}  # moves an answer does not mention, per prompt
        self.trouble: dict[int, ExplainError] = {}  # number of the request -> what happens to it

    def wait(self, seconds: int) -> None:
        self.waits.append(seconds)

    def ask(self, model, *, system, prompt, schema, effort):
        if len(self.calls) >= self.quota:
            raise ExplainError("quota used up")
        arm = "facts" if "chess library" in prompt else "engine only"
        self.calls.append(arm)
        if error := self.trouble.get(len(self.calls)):
            raise error
        why = "Your knight on f3 was needed." if arm == "facts" else "Your queen on a1 hangs after Qh5."
        return Answer(json.dumps({"moments": [
            {"ply": ply, "headline": "H", "why_played_move_is_worse": why, "idea_behind_better_move": "I", "lesson": "L"}
            for ply in (0, 2) if f"(ply {ply})" in prompt and ply not in self.left_out.get(arm, ())
        ], "summary": ""}), 1, 1)

    def answers(self) -> dict:
        return json.loads((self.out / "answers.json").read_text())

    def main(self, *args) -> tuple[int, str]:
        output = io.StringIO()
        with redirect_stdout(output):
            code = accuracy.main([*args, "--out", str(self.out)])
        return code, output.getvalue()

    def mark(self, marks) -> None:
        (self.out / "marks.csv").write_text("text,wrong_claims,note\n" + "".join(f"{i},{m},\n" for i, m in enumerate(marks, 1)))

    def test_ask_then_score(self):
        self.assertEqual(self.main("ask", "meplayer", "--moves", "3")[0], 0)
        self.assertEqual(self.calls, ["facts", "engine only"] * 2)
        self.assertEqual(accuracy.prepare.call_args.args[1].max_moments, 3)
        sheet = (self.out / "grade.html").read_text()
        self.assertEqual(sheet.count("<h2>Text "), 6)
        for telling in ("engine only", "facts", "uuid-"):
            self.assertNotIn(telling, sheet.partition("<body>")[2])
        for needed in ("Winning chance 60% before it, 30% after it", "Best line:", "Other candidates:"):
            self.assertEqual(sheet.count(needed), 6)  # the texts may talk about all of these
        code, output = self.main("score")
        self.assertEqual(code, 0)
        self.assertIn("facts        0 of 3 texts", output)
        self.assertIn("engine only  3 of 3 texts have a suspicious claim (6 in total)", output)
        self.assertIn("6 texts are not marked yet", output)

        self.mark([1 if item["arm"] == "engine only" else 0 for item in accuracy.shuffled(self.answers()["items"])])
        output = self.main("score")[1].partition("Marked by hand")[2].partition("Found by code")[0]
        self.assertIn("facts        0 of 3 texts", output)
        self.assertIn("engine only  3 of 3 texts", output)

    def test_an_unusable_answer_costs_only_that_game(self):
        # It used to stop the run, and every later run at the same game again.
        self.trouble = {2: UnusableAnswer("declined")}
        self.quota = 4
        self.assertEqual(self.main("ask", "meplayer", "--moves", "4")[0], 1)
        self.quota = 99
        self.assertEqual(self.main("ask", "meplayer", "--moves", "4")[0], 0)
        self.assertEqual(len(self.calls), 6)  # two per game, and none of them again
        self.assertEqual(self.answers()["skipped"], {"uuid-0": "engine only: declined"})
        self.assertEqual(self.answers()["games"], ["uuid-1", "uuid-2"])
        self.assertIn("Game uuid-0 is not compared", self.main("score")[1])

    def test_a_busy_model_is_asked_again_and_then_given_up_on(self):
        busy = ExplainError("busy", retryable=True)
        self.trouble = {1: busy, 2: busy}
        self.assertEqual(self.main("ask", "meplayer", "--moves", "2")[0], 0)
        self.assertEqual(self.waits, [30, 120])
        self.trouble = {n: busy for n in range(50)}
        self.out /= "another run"
        self.assertEqual(self.main("ask", "meplayer", "--moves", "2")[0], 1)
        self.assertEqual(self.waits, [30, 120] * 2)

    def test_a_move_left_out_by_one_prompt_is_not_on_the_sheet(self):
        self.left_out = {"facts": (2,)}
        self.main("ask", "meplayer", "--moves", "3")
        self.assertEqual((self.out / "grade.html").read_text().count("<h2>Text "), 6)  # three moves from three games
        output = self.main("score")[1]
        self.assertIn('"facts" left out 2 moves', output)
        self.assertNotIn('"engine only" left out', output)

    def test_a_used_up_quota_loses_no_finished_game(self):
        self.quota = 3
        self.assertEqual(self.main("ask", "meplayer", "--moves", "4")[0], 1)
        self.assertFalse((self.out / "grade.html").exists())
        self.quota = 99
        self.assertEqual(self.main("ask", "meplayer", "--moves", "4")[0], 0)
        self.assertEqual(self.calls, ["facts", "engine only", "facts", "facts", "engine only"])

    def test_a_marked_run_is_closed(self):
        # More texts would move every number, and the marks would belong to other texts.
        self.main("ask", "meplayer", "--moves", "30")  # there are only 8 moves
        for row in ("1,1,", "1,,looks odd"):
            marks = "text,wrong_claims,note\n" + row + "\n" + "".join(f"{n},,\n" for n in range(2, 17))
            (self.out / "marks.csv").write_text(marks)
            before = (self.out / "answers.json").read_text(), len(self.calls)
            accuracy.recent_games.return_value = [game_record("newer"), *accuracy.recent_games.return_value]
            self.assertEqual(self.main("ask", "meplayer", "--moves", "30")[0], 1)
            self.assertEqual(((self.out / "answers.json").read_text(), len(self.calls)), before)
            self.assertEqual((self.out / "marks.csv").read_text(), marks)

    def test_the_sheet_keeps_its_texts_when_a_later_run_is_cut_off(self):
        self.main("ask", "meplayer", "--moves", "30")  # 8 moves are all there is
        order = [accuracy.identity(item) for item in accuracy.shuffled(self.answers()["items"])]
        accuracy.recent_games.return_value = [game_record("n1"), game_record("n2"), *accuracy.recent_games.return_value]
        self.quota = len(self.calls) + 3
        self.assertEqual(self.main("ask", "meplayer", "--moves", "30")[0], 1)
        self.assertEqual(len(self.answers()["items"]), 20)
        self.mark([1 if arm == "engine only" else 0 for _, _, arm in order])
        code, output = self.main("score")
        self.assertEqual(code, 0)
        self.assertIn("better for 8 moves, worse for 0", output.partition("Found by code")[0])

    def test_marks_made_while_asking_are_kept(self):
        self.main("ask", "meplayer", "--moves", "30")
        accuracy.recent_games.return_value = [game_record("n1"), *accuracy.recent_games.return_value]
        marking = lambda *a, **k: self.mark(["1"] * 16) or (CTX, pipeline.Analysis([moment(0)], [], [], []))
        with mock.patch.object(accuracy, "prepare", side_effect=marking):
            self.assertEqual(self.main("ask", "meplayer", "--moves", "30")[0], 1)
        self.assertEqual(accuracy.read_marks(self.out / "marks.csv")[0], ("1", "1", ""))
        self.assertEqual(self.main("score")[0], 0)

    def test_fewer_moves_than_asked_for_is_said(self):
        with self.assertLogs("chess_review", "WARNING") as logs:
            self.main("ask", "meplayer", "--moves", "30")
        self.assertIn("Only 8 of 30 moves", logs.output[0])

    def test_scoring_needs_a_finished_sheet(self):
        self.quota = 3
        self.main("ask", "meplayer", "--moves", "4")
        with self.assertLogs("chess_review", "ERROR") as logs:
            self.assertEqual(self.main("score")[0], 1)
        self.assertIn("no marking sheet yet", logs.output[0])

    def test_marks_must_be_numbers_and_complete(self):
        self.main("ask", "meplayer", "--moves", "2")
        for marks in (["1", "two", "", ""], ["1"], ["-1", "", "", ""]):
            self.mark(marks)
            self.assertEqual(self.main("score")[0], 1)
        for text in ("text;wrong_claims;note\n1;0;\n", "text,wrong_claims,note\n1,0,\n2,0,\n3,0,\n4,0,\n4,1,\n"):
            (self.out / "marks.csv").write_text(text)
            self.assertEqual(self.main("score")[0], 1)

    def test_other_options_do_not_mix_with_an_earlier_run(self):
        self.main("ask", "meplayer", "--moves", "2")
        self.assertEqual(self.main("ask", "meplayer", "--moves", "3")[0], 1)
        self.assertEqual(self.main("ask", "meplayer", "--moves", "2", "--seconds", "1")[0], 1)


class RecentGamesTest(unittest.TestCase):
    def test_a_game_that_cannot_be_read_is_left_out(self):
        good, bad = fetched_game(1, "rapid", 100), fetched_game(2, "rapid", 200) | {"pgn": "1. e4 P-K4"}
        with mock.patch.object(accuracy, "fetch_month", side_effect=[([good, bad], ""), ([], ""), ([], "")]) as fetch:
            with self.assertLogs("chess_review", "WARNING"):
                found = accuracy.recent_games("meplayer", datetime(2026, 1, 15))
        self.assertEqual([game.uuid for game in found], ["uuid-1"])
        self.assertEqual([call.args[1:] for call in fetch.call_args_list], [(2026, 1), (2025, 12), (2025, 11)])


if __name__ == "__main__":
    unittest.main()
