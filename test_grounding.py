import json
import random
import unittest

from evaluate import evaluate, score
from paired import epoch_indices, pack, paired_delta, pairs, summarize, target, unpack
from prepare_data import candidates


class GroundingTests(unittest.TestCase):
    def test_box_refers_to_holder(self):
        person = dict(
            name="man",
            x=15,
            y=5,
            w=35,
            h=65,
            attributes=[],
            relations=[{"name": "holding", "object": "2"}],
        )
        umbrella = dict(
            name="umbrella", x=55, y=2, w=15, h=12, attributes=[], relations=[]
        )
        graph = {"width": 100, "height": 80, "objects": {"1": person, "2": umbrella}}
        _, singles = candidates("img", graph)
        row = singles[0][0]
        self.assertEqual(
            (row["answer"], row["target_object_id"], row["bbox"]),
            ("umbrella", "1", [15, 5, 50, 70]),
        )

    def test_non_square_coordinates_and_wrong_box(self):
        row = {"answer": "gray", "size": [400, 200], "bbox": [40, 20, 160, 100]}
        result = score(
            row, json.dumps({"answer": "grey", "bbox_2d": [100, 100, 400, 500]})
        )
        self.assertTrue(result["joint"])
        wrong = score(row, '{"answer":"gray","bbox_2d":[700,700,900,900]}')
        self.assertTrue(wrong["answer"])
        self.assertFalse(wrong["joint"])
        self.assertFalse(score(row, '{"answer":"gray","bbox_2d":[1,1,0,0]}')["format"])

    def test_missing_prediction_fails_pair(self):
        row = {
            "id": "a",
            "kind": "color",
            "pair_id": "p",
            "answer": "red",
            "size": [20, 20],
            "bbox": [0, 0, 20, 20],
        }
        report, _ = evaluate(
            [row, dict(row, id="b")],
            {"a": '{"answer":"red","bbox_2d":[0,0,1000,1000]}'},
        )
        self.assertEqual(report["all"]["joint"], 0.5)
        self.assertEqual(report["pairs"]["both_joint"], 0.0)
        self.assertEqual(report["missing_predictions"], 1)


class PairTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(
                id=side,
                pair_id="one",
                image="one.jpg",
                size=[400, 200],
                question=f"What color is the {side}-hand hat?",
                answer=color,
                bbox=box,
            )
            for side, color, box in [
                ("left", "blue", [0, 50, 40, 100]),
                ("right", "red", [300, 0, 400, 200]),
            ]
        ]

    def test_matched_training_order(self):
        single = epoch_indices(16, random.Random(42), "independent")[::-1]
        packed = epoch_indices(8, random.Random(42), "packed")[::-1]
        self.assertEqual(single, [j for i in packed for j in (2 * i, 2 * i + 1)])

    def test_round_trip_and_cost(self):
        group = pairs(self.rows[::-1])[0]
        item = pack(group)
        gold = target(item)
        self.assertEqual(gold["left"]["bbox_2d"], [0, 250, 100, 500])
        outputs = unpack(item, {"raw": json.dumps(gold), "visual_tokens": 275})
        metrics = summarize(group, {p["id"]: p for p in outputs})
        self.assertEqual(metrics["both_joint"], 1)
        self.assertEqual(metrics["visual_tokens_per_question"], 137.5)
        missing = unpack(item, {"raw": '{"left": {}}', "visual_tokens": 275})
        self.assertEqual(len(missing), 2)
        self.assertEqual(summarize(group, {p["id"]: p for p in missing})["joint"], 0)

    def test_missing_or_mismatched_pair(self):
        with self.assertRaises(ValueError):
            pairs(self.rows[:1])
        self.rows[1]["image"] = "other.jpg"
        with self.assertRaises(ValueError):
            pairs(self.rows)

    def test_correct_answers_with_swapped_boxes_fail_pair(self):
        group = pairs(self.rows)[0]
        item = pack(group)
        result = target(item)
        left, right = result["left"], result["right"]
        left["bbox_2d"], right["bbox_2d"] = right["bbox_2d"], left["bbox_2d"]
        records = unpack(item, {"raw": json.dumps(result), "visual_tokens": 144})
        metrics = summarize(group, {r["id"]: r for r in records})
        self.assertEqual(metrics["both_answers"], 1)
        self.assertEqual(metrics["both_joint"], 0)
        self.assertEqual(metrics["joint"], 0)
        self.assertEqual(metrics["opposite_box_hit"], 1)
        self.assertEqual(metrics["overlapping_predictions"], 0)
        right["bbox_2d"] = left["bbox_2d"]
        records = unpack(item, {"raw": json.dumps(result), "visual_tokens": 144})
        repeated = summarize(group, {r["id"]: r for r in records})
        self.assertEqual(repeated["overlapping_predictions"], 1)
        self.assertEqual(repeated["opposite_box_hit"], 0.5)

    def test_bootstrap_preserves_paired_outcomes(self):
        base = [{"both_joint": value} for value in (0, 1, 1, 0)]
        same = paired_delta(base, base, "both_joint")
        self.assertEqual(same["ci95"], [0, 0])
        candidate = [{"both_joint": value} for value in (1, 0, 1, 1)]
        delta = paired_delta(base, candidate, "both_joint")
        self.assertEqual(delta["images_increased"], 2)
        self.assertEqual(delta["images_decreased"], 1)
        self.assertEqual(delta["change"], 0.25)

    def test_same_color_is_an_explicit_control(self):
        objects = {
            str(x): dict(name="hat", x=x, y=5, w=25, h=20, attributes=["blue"])
            for x in (0, 60)
        }
        graph = dict(width=100, height=80, objects=objects)
        self.assertEqual(candidates("one", graph)[0], [])
        self.assertEqual(len(candidates("one", graph, same_answer=True)[0]), 1)


if __name__ == "__main__":
    unittest.main()
