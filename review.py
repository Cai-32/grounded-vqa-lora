"""Review annotations or compare two sets of model predictions side by side."""

import argparse
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

from evaluate import evaluate, load_predictions, parse_prediction


def panel(src, size, label, answer, box, result=None):
    w, h = size
    caption = f"{label} · {html.escape(answer or '—')}"
    color = "#00ff80"
    if result is not None:
        caption += f" · IoU {result['iou']:.3f}"
        if not result["joint"]:
            color = "#ff7040"
    rect = ""
    if box:
        x1, y1, x2, y2 = box
        rect = (
            f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" '
            f'fill="none" stroke="{color}" stroke-width="2" vector-effect="non-scaling-stroke"/>'
        )
    return (
        f'<figure><svg viewBox="0 0 {w} {h}" aria-label="{label}">'
        f'<image href="{src}" width="{w}" height="{h}"/>{rect}</svg>'
        f"<figcaption>{caption}</figcaption></figure>"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/dev.jsonl"))
    p.add_argument("--out", type=Path, default=Path("runs/dev-review.html"))
    p.add_argument("--compare", nargs=2, type=Path, metavar=("RUN_A", "RUN_B"))
    p.add_argument("--labels", nargs=2, default=("Base", "LoRA"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(s) for s in args.data.read_text(encoding="utf-8").splitlines()]
    runs = []
    for label, path in zip(args.labels, args.compare or []):
        predictions = load_predictions(path)
        _, details = evaluate(rows, predictions)
        runs.append((html.escape(label), predictions, {d["id"]: d for d in details}))
    cards = []
    for row in sorted(rows, key=lambda r: (r.get("pair_id", r["id"]), r["id"])):
        path = args.data.parent / row["image"]
        if not path.is_file():
            raise FileNotFoundError(path)
        src = quote(Path(os.path.relpath(path, args.out.parent)).as_posix())
        key = row["id"]
        panels = [panel(src, row["size"], "Reference", row["answer"], row["bbox"])]
        w, h = row["size"]
        for label, predictions, details in runs:
            answer, box = parse_prediction(predictions.get(key, ""))
            if box:
                box = [n * dim / 1000 for n, dim in zip(box, (w, h, w, h))]
            panels.append(panel(src, row["size"], label, answer, box, details[key]))
        cards.append(
            f'<section id="{html.escape(key)}"><b>{html.escape(row["question"])}</b>'
            f'<small>{html.escape(key)}</small><div>{"".join(panels)}</div></section>'
        )
    note = (
        "<p>Green: reference or joint pass. Orange: joint miss. Missing boxes are omitted.</p>"
        if runs
        else ""
    )
    layout = "" if runs else "main,"
    args.out.write_text(
        '<!doctype html><meta charset="utf-8"><title>Grounded VQA review</title>'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<style>body{max-width:1320px;margin:auto;padding:1rem;font:16px system-ui}"
        + layout
        + "div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:16px}"
        "section{border-top:1px solid #ccc;padding-block:16px}figure{margin:0}"
        "svg{width:100%;height:280px;background:#f3f4f6}"
        "small{display:block;color:#666;margin-bottom:8px}</style>"
        + note
        + "<main>"
        + "".join(cards)
        + "</main>",
        encoding="utf-8",
    )
    print(args.out)


if __name__ == "__main__":
    main()
