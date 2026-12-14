import json
import unittest

from evaluate import evaluate, score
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


if __name__ == "__main__":
    unittest.main()
