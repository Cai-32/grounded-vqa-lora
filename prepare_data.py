"""Build image-disjoint pilot splits from the official GQA scene graphs."""

import argparse
import hashlib
import json
import random
import zipfile
from itertools import chain
from pathlib import Path

import requests

COLORS = set(
    "red blue green yellow black white brown gray grey purple orange pink tan beige".split()
)
PEOPLE = set(
    "man woman boy girl person child lady gentleman player skier snowboarder rider".split()
)
NOUNS = set(
    "car bus truck motorcycle bicycle boat umbrella chair bench suitcase bag backpack cup bowl plate shirt jacket hat shoe bottle bird dog cat horse cow sheep surfboard skateboard helmet ball clock vase flower apple banana".split()
)
GRAPH_URL = "https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip"


def bbox(obj, width, height):
    x, y, w, h = (obj[k] for k in ("x", "y", "w", "h"))
    return [max(0, x), max(0, y), min(width, x + w), min(height, y + h)]


def candidates(iid, graph, *, same_answer=False):
    groups = {}
    objects = graph["objects"]
    width, height = graph["width"], graph["height"]
    for oid, obj in objects.items():
        name = "person" if obj["name"] in PEOPLE else obj["name"]
        if name == "person" or name in NOUNS:
            groups.setdefault(name, []).append((oid, obj))
    pairs, singles = [], []
    for name, group in sorted(groups.items()):
        if len(group) > 2:
            continue
        group.sort(key=lambda item: item[1]["x"] + item[1]["w"] / 2)
        boxes = [bbox(obj, width, height) for _, obj in group]
        if any(min(x2 - x1, y2 - y1) < 14 for x1, y1, x2, y2 in boxes):
            continue
        if len(group) == 2:
            left, right = boxes
            if left[2] > right[0]:
                continue
        kind = "holding" if name == "person" else "color"
        rows = []
        for k, (oid, obj) in enumerate(group):
            side = ("left-hand ", "right-hand ")[k] if len(group) == 2 else ""
            if kind == "color":
                answers = {
                    a.replace("grey", "gray") for a in obj["attributes"] if a in COLORS
                }
                question = f"What color is the {side}{name}? Box the {side}{name}."
            else:
                held = {
                    r["object"]
                    for r in obj["relations"]
                    if r["name"] == "holding" and r["object"] in objects
                }
                if len(held) != 1:
                    continue
                answers = {objects[next(iter(held))]["name"]}
                question = f"What is the {side}person holding? Box the {side}person."
            if len(answers) != 1:
                continue
            rows.append(
                dict(
                    id=f"{iid}-{oid}-{kind}",
                    image_id=iid,
                    target_object_id=oid,
                    image=f"images/{iid}.jpg",
                    size=[width, height],
                    kind=kind,
                    question=question,
                    answer=answers.pop(),
                    bbox=boxes[k],
                )
            )
        if (
            len(group) == 2
            and len(rows) == 2
            and (rows[0]["answer"] == rows[1]["answer"]) == same_answer
        ):
            for row in rows:
                row["pair_id"] = f"{iid}-{name}-{kind}"
            pairs.append(rows)
        elif len(group) == 1 and rows:
            singles.append(rows)
    return pairs, singles


def collect(graphs, ids, count, seed):
    rng = random.Random(seed)
    ids = sorted(ids)
    rng.shuffle(ids)
    pairs, singles = [], {"holding": [], "color": []}
    goal_pairs = count // 5
    goal_holding = count // 3
    for iid in ids:
        p, s = candidates(iid, graphs[iid])
        if p and len(pairs) < goal_pairs:
            pairs.append(rng.choice(p))
        elif s:
            by_kind = {k: [v for v in s if v[0]["kind"] == k] for k in singles}
            for kind in ("holding", "color"):
                if by_kind[kind] and len(singles[kind]) < count:
                    singles[kind].append(rng.choice(by_kind[kind]))
                    break
        if (
            len(pairs) == goal_pairs
            and len(singles["holding"]) >= goal_holding
            and len(singles["color"]) >= count - 2 * goal_pairs - goal_holding
        ):
            break
    slots = count - 2 * len(pairs)
    holding = min(
        len(singles["holding"]), max(goal_holding, slots - len(singles["color"]))
    )
    rows = list(
        chain.from_iterable(
            pairs + singles["holding"][:holding] + singles["color"][: slots - holding]
        )
    )
    if len(rows) != count:
        raise ValueError(f"Requested {count} samples; only found {len(rows)}")
    rng.shuffle(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--train", type=int, default=128)
    p.add_argument("--dev", type=int, default=100)
    p.add_argument("--test", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    path = args.root / "raw" / "sceneGraphs.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        partial = path.with_suffix(".part")
        with requests.get(GRAPH_URL, stream=True, timeout=(20, 90)) as r:
            r.raise_for_status()
            with partial.open("wb") as output:
                for chunk in r.iter_content(1 << 20):
                    output.write(chunk)
        with zipfile.ZipFile(partial) as z:
            if z.testzip():
                raise ValueError("Corrupt scene graphs archive")
        partial.replace(path)
    with zipfile.ZipFile(path) as z:
        train = json.load(z.open("train_sceneGraphs.json"))
        dev_ids = {
            i
            for i in train
            if int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) % 10 == 0
        }
        splits = {
            "train": collect(train, train.keys() - dev_ids, args.train, args.seed),
            "dev": collect(train, dev_ids, args.dev, args.seed),
        }
        del train
        test = json.load(z.open("val_sceneGraphs.json"))
        splits["test"] = collect(test, test.keys(), args.test, args.seed)
    used = set()
    for name, rows in splits.items():
        ids = {r["image_id"] for r in rows}
        if ids & used:
            raise ValueError("Image overlap across splits")
        used |= ids
        dest = args.root / f"{name}.jsonl"
        dest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(
            f"{name}: {len(rows)} questions, {len(ids)} images, {sum('pair_id' in r for r in rows)//2} pairs"
        )


if __name__ == "__main__":
    main()
