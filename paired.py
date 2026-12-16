"""Paired-color experiment: prepare matched updates and score both sides per image."""

import argparse
import json
import math
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

from evaluate import iou, normalize, parse_prediction, score
from pair_data import read_rows

PACKED_RULE = (
    'Return just one JSON object with keys "left" and "right", in that order. '
    'Each value is an object with keys "answer" (short English answer) and '
    '"bbox_2d" (the requested target box [x1,y1,x2,y2], coordinates 0 to 1000).'
)


def pairs(rows):
    groups = defaultdict(dict)
    seen = set()
    for r in rows:
        words = set(r["question"].lower().split())
        sides = words.intersection({"left-hand", "right-hand"})
        if len(sides) != 1 or r["id"] in seen:
            raise ValueError(f"Bad question or duplicate ID: {r['id']}")
        side = sides.pop()
        group = groups[r["pair_id"]]
        if side in group:
            raise ValueError("Duplicate question side")
        group[side] = r
        seen.add(r["id"])
    result = []
    for group in groups.values():
        if len(group) != 2:
            raise ValueError("Both sides are required")
        left, right = group["left-hand"], group["right-hand"]
        if (
            left["image"] != right["image"]
            or left["question"].replace("left-hand", "right-hand") != right["question"]
        ):
            raise ValueError("Pair must use the same image and differ only by side")
        result.append((left, right))
    if not result or len({a["image"] for a, _ in result}) != len(result):
        raise ValueError("Expected one pair per image for image-level resampling")
    return result


def pack(group):
    left, right = group
    return {
        "id": left["pair_id"],
        "image": left["image"],
        "size": left["size"],
        "question": left["question"] + "\n" + right["question"],
        "sides": {"left": left, "right": right},
    }


def target(row):
    if "sides" in row:
        return {side: target(r) for side, r in row["sides"].items()}
    w, h = row["size"]
    box = [round(1000 * n / dim) for n, dim in zip(row["bbox"], (w, h, w, h))]
    return {"answer": row["answer"], "bbox_2d": box}


def epoch_indices(n, rng, layout):
    # pop() visits the same image order for both layouts, then left before right.
    ids = list(range(n // 2 if layout == "independent" else n))
    rng.shuffle(ids)
    if layout == "independent":
        return [i for k in ids for i in (2 * k + 1, 2 * k)]
    return ids


def unpack(row, record):
    if "sides" not in row:
        return [record]
    raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", record["raw"], flags=re.I)
    try:
        item = json.loads(raw)
    except ValueError:
        item = None
    if not isinstance(item, dict) or set(item) != {"left", "right"}:
        item = {}
    result = []
    for side, source in row["sides"].items():
        entry = {
            "id": source["id"],
            "raw": json.dumps(item.get(side)),
            "visual_tokens": record["visual_tokens"] / 2,
        }
        if side == "left":
            entry["packed_raw"] = record["raw"]
        result.append(entry)
    return result


def summarize(group, predictions):
    records = [predictions[r["id"]] for r in group]
    values = [score(row, item["raw"]) for row, item in zip(group, records)]
    answers, boxes = zip(*(parse_prediction(item["raw"]) for item in records))
    # Reference boxes are disjoint. Check for repeated predictions and side swaps.
    opposite_hits = [
        score(row, item["raw"])["box"] for row, item in zip(group, reversed(records))
    ]
    joint = [v["joint"] for v in values]
    return {
        **{
            k: sum(v[k] for v in values) / 2
            for k in ("format", "answer", "box", "joint")
        },
        "both_joint": int(all(joint)),
        "both_answers": int(all(v["answer"] for v in values)),
        "both_boxes": int(all(v["box"] for v in values)),
        "left_joint": int(joint[0]),
        "right_joint": int(joint[1]),
        "same_answer": int(
            all(answers) and normalize(answers[0]) == normalize(answers[1])
        ),
        "overlapping_predictions": int(all(boxes) and iou(*boxes) >= 0.5),
        "opposite_box_hit": sum(opposite_hits) / 2,
        "visual_tokens_per_question": sum(item["visual_tokens"] for item in records)
        / 2,
    }


def read_run(path, rows, groups):
    records = read_rows(path)
    by_id = {r["id"]: r for r in records}
    expected = {r["id"] for r in rows}
    if len(by_id) != len(records) or set(by_id) != expected:
        raise ValueError(f"Missing, unexpected or duplicated IDs in {path}")
    for rec in records:
        tokens = rec["visual_tokens"]
        if (
            not isinstance(rec["raw"], str)
            or type(tokens) not in (int, float)
            or not math.isfinite(tokens)
            or tokens <= 0
        ):
            raise ValueError(f"Bad prediction or token count in {path}")
    return [summarize(group, by_id) for group in groups]


def paired_delta(base, treatment, key):
    differences = [b[key] - a[key] for a, b in zip(base, treatment, strict=True)]
    # Each bootstrap unit is a whole image. Keep the two arms paired.
    rng = random.Random(42)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(5000))
    return {
        "change": statistics.mean(differences),
        "ci95": [samples[125], samples[4874]],
        "images_increased": sum(d > 0 for d in differences),
        "images_decreased": sum(d < 0 for d in differences),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        required=True,
        help="First file is the reference arm for all comparisons",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = read_rows(args.data)
    groups = pairs(rows)
    report = {"images": len(groups), "questions": len(rows), "methods": {}}
    reference = None
    for path in args.predictions:
        if path.stem in report["methods"]:
            p.error("Use unique prediction file names")
        scores = read_run(path, rows, groups)
        result = {k: statistics.mean(row[k] for row in scores) for k in scores[0]}
        if reference is None:
            reference = scores
            report["reference"] = path.stem
        else:
            result["vs_reference"] = {
                key: paired_delta(reference, scores, key)
                for key in (
                    "joint",
                    "both_joint",
                    "answer",
                    "box",
                    "same_answer",
                    "overlapping_predictions",
                    "opposite_box_hit",
                )
            }
        report["methods"][path.stem] = result
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
