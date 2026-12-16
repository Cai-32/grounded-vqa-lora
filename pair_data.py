"""Build an image-disjoint diagnostic split for left/right color questions."""

import argparse
import hashlib
import json
import random
import zipfile
from pathlib import Path

from prepare_data import candidates


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sample(graphs, exclude, count, seed, split):
    rng = random.Random(seed)
    ids = sorted(set(graphs) - exclude)
    rng.shuffle(ids)
    rows = []
    for iid in ids:
        # Reserve train-graph IDs in exactly the same way as prepare_data.py.
        if split in ("pair_train", "pair_dev", "pair_mix"):
            dev = int(hashlib.sha256(iid.encode()).hexdigest()[:8], 16) % 10 == 0
            if dev != (split == "pair_dev"):
                continue
        pairs, _ = candidates(
            iid, graphs[iid], same_answer=split in ("pair_same", "pair_mix")
        )
        colors = [pair for pair in pairs if pair[0]["kind"] == "color"]
        if colors:
            rows.extend(rng.choice(colors))
        if len(rows) == 2 * count:
            return rows
    raise ValueError(f"Found only {len(rows) // 2} eligible images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--train", type=int, default=128)
    parser.add_argument("--dev", type=int, default=64)
    parser.add_argument("--test", type=int, default=160)
    parser.add_argument("--same", type=int, default=64)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    if args.train < 4 or min(args.dev, args.test, args.same) <= 0:
        parser.error("Use at least four training pairs and positive evaluation counts")
    used = {
        r["image_id"]
        for name in ("train", "dev", "test")
        for r in read_rows(args.root / f"{name}.jsonl")
    }
    with zipfile.ZipFile(args.root / "raw" / "sceneGraphs.zip") as z:
        for source, splits in (
            (
                "train",
                [
                    ("pair_dev", args.dev),
                    ("pair_train", args.train),
                    ("pair_mix", args.train // 4),
                ],
            ),
            ("val", [("pair_test", args.test), ("pair_same", args.same)]),
        ):
            with z.open(f"{source}_sceneGraphs.json") as file:
                graphs = json.load(file)
            for split, count in splits:
                rows = sample(graphs, used, count, args.seed, split)
                used.update(r["image_id"] for r in rows)
                if split == "pair_mix":
                    # Replace every fourth training pair, keeping the other images in place.
                    mixed = read_rows(args.root / "pair_train.jsonl")
                    for i in range(count):
                        start = 2 * (4 * i + 3)
                        mixed[start : start + 2] = rows[2 * i : 2 * i + 2]
                    rows = mixed
                path = args.root / f"{split}.jsonl"
                content = "".join(json.dumps(r) + "\n" for r in rows)
                path.write_text(content, encoding="utf-8")
                print(f"{split}: {len(rows)} questions, {len(rows)//2} image pairs")
            del graphs


if __name__ == "__main__":
    main()
