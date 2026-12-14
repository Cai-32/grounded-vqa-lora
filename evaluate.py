"""Score answers and referring-object boxes, including same-image target switches."""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def normalize(text):
    text = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    text = " ".join(text.split())
    text = re.sub(r"^(?:a|an|the) ", "", text)
    return {"grey": "gray"}.get(text, text)


def iou(a, b):
    dx = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = dx * dy
    return inter / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    )


def parse_prediction(raw):
    # A fenced JSON object is accepted; prose or multiple objects are invalid.
    raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.I)
    try:
        item = json.loads(raw)
    except ValueError:
        item = {}
    if not isinstance(item, dict):
        item = {}
    answer = item.get("answer")
    box = item.get("bbox_2d")
    has_answer = isinstance(answer, str) and bool(answer.strip())
    valid_box = (
        isinstance(box, list)
        and len(box) == 4
        and all(
            type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1000 for x in box
        )
        and box[0] < box[2]
        and box[1] < box[3]
    )
    return answer if has_answer else None, box if valid_box else None


def score(row, raw):
    answer, box = parse_prediction(raw)
    match = bool(answer and normalize(answer) == normalize(row["answer"]))
    overlap = 0.0
    if box:
        w, h = row["size"]
        overlap = iou([a * d / 1000 for a, d in zip(box, (w, h, w, h))], row["bbox"])
    return {
        "format": bool(answer and box),
        "answer": match,
        "box": overlap >= 0.5,
        "joint": match and overlap >= 0.5,
        "iou": round(overlap, 5),
    }


def evaluate(rows, predictions):
    keys = {r["id"] for r in rows}
    if len(keys) != len(rows) or predictions.keys() - keys:
        raise ValueError("Duplicate sample or predictions for unknown IDs")
    details, groups, pairs = [], defaultdict(list), defaultdict(list)
    for row in rows:
        result = score(row, predictions.get(row["id"], ""))
        details.append({"id": row["id"], **result})
        groups["all"].append(result)
        groups[row["kind"]].append(result)
        if "pair_id" in row:
            pairs[row["pair_id"]].append(result["joint"])
    report = {
        k: {
            "n": len(v),
            **{
                m: sum(x[m] for x in v) / len(v)
                for m in ("format", "answer", "box", "joint")
            },
        }
        for k, v in groups.items()
    }
    complete = [v for v in pairs.values() if len(v) == 2]
    report["pairs"] = {
        "n": len(complete),
        "both_joint": sum(map(all, complete)) / len(complete) if complete else None,
        "incomplete": len(pairs) - len(complete),
    }
    report["missing_predictions"] = len(keys - predictions.keys())
    return report, details


def load_predictions(path):
    predictions = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        if obj["id"] in predictions:
            raise ValueError("Duplicate prediction ID")
        predictions[obj["id"]] = obj["raw"]
    return predictions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines()]
    pred = load_predictions(args.predictions)
    report, details = evaluate(rows, pred)
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(
            json.dumps({"summary": report, "details": details}, indent=2),
            encoding="utf-8",
        )
