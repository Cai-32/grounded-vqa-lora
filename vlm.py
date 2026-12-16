"""Train a language-side QLoRA adapter or generate grounded answers."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen3VLForConditionalGeneration,
)

from paired import PACKED_RULE, epoch_indices, pack, pairs, target, unpack

RULE = (
    'Return just one JSON object with keys "answer" (short English answer) and '
    '"bbox_2d" (the requested target box [x1,y1,x2,y2], coordinates 0 to 1000).'
)


def example(processor, row, root):
    with Image.open(root / row["image"]) as im:
        image = im.convert("RGB")
    if list(image.size) != row["size"]:
        raise ValueError(f"Image dimensions changed for {row['id']}")
    rule = PACKED_RULE if "sides" in row else RULE
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": row["question"] + "\n" + rule},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return image, messages, prompt


def training_batch(processor, row, root):
    image, messages, prompt = example(processor, row, root)
    batch = processor(text=[prompt], images=[image], return_tensors="pt")
    answer = json.dumps(target(row))
    messages.append(
        {"role": "assistant", "content": [{"type": "text", "text": answer}]}
    )
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    # Expand visual tokens only once. The assistant suffix contains no image.
    if not text.startswith(prompt):
        raise ValueError("The assistant template does not extend the inference prompt")
    suffix = processor.tokenizer(
        text[len(prompt) :], add_special_tokens=False, return_tensors="pt"
    ).input_ids
    context = batch["input_ids"]
    batch["input_ids"] = torch.cat([context, suffix], dim=1)
    batch["attention_mask"] = torch.cat(
        [batch["attention_mask"], torch.ones_like(suffix)], dim=1
    )
    batch["labels"] = torch.cat([torch.full_like(context, -100), suffix], dim=1)
    return batch.to("cuda")


def load(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for the 4-bit local configuration")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.image_processor.size = {
        "shortest_edge": 64 * 32**2,
        "longest_edge": args.visual_tokens * 32**2,
    }
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["visual", "lm_head"],
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=dtype,
        device_map={"": 0},
        quantization_config=quant,
        attn_implementation="sdpa",
    )
    return processor, model, dtype


def train(args, rows, processor, base, dtype):
    base.requires_grad_(False)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, config)
    model.train()
    model.base_model.model.model.visual.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    rng = random.Random(args.seed)
    order = []
    losses = []
    started = time.perf_counter()
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(args.accum):
            if not order:
                order = epoch_indices(len(rows), rng, args.layout)
            batch = training_batch(processor, rows[order.pop()], args.data.parent)
            with torch.autocast("cuda", dtype=dtype):
                loss = model(**batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            total += loss.item()
            (loss / args.accum).backward()
        grad = torch.nn.utils.clip_grad_norm_(
            params, 1.0, error_if_nonfinite=True
        ).item()
        opt.step()
        losses.append(total / args.accum)
        print(f"step={step+1} loss={losses[-1]:.4f} grad_norm={grad:.4f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    summary = {
        "layout": args.layout,
        "train_seconds_including_save": round(time.perf_counter() - started, 2),
        "steps": args.steps,
        "accum": args.accum,
        "lr": args.lr,
        "losses": losses,
        "seed": args.seed,
        "visual_tokens_cap": args.visual_tokens,
        "trainable_parameters": sum(p.numel() for p in params),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
    }
    (args.out / "training.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)


def inference_model(args, processor, model):
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()
    processor.tokenizer.padding_side = "left"
    return model


@torch.inference_mode()
def generate_batch(rows, root, processor, model):
    images, prompts = [], []
    for row in rows:
        image, _, prompt = example(processor, row, root)
        images.append(image)
        prompts.append(prompt)
    batch = processor(
        text=prompts, images=images, return_tensors="pt", padding=True
    ).to("cuda")
    tokens = model.generate(
        **batch, do_sample=False, max_new_tokens=128 if "sides" in rows[0] else 96
    )
    results = processor.batch_decode(
        tokens[:, batch["input_ids"].shape[1] :], skip_special_tokens=True
    )
    merge = processor.image_processor.merge_size
    counts = (batch["image_grid_thw"].prod(-1) // merge**2).tolist()
    return [
        {"id": row["id"], "raw": raw, "visual_tokens": count}
        for row, raw, count in zip(rows, results, counts, strict=True)
    ]


def predict(args, rows, processor, model):
    model = inference_model(args, processor, model)
    processor.image_processor.size["shortest_edge"] = args.min_visual_tokens * 32**2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(args.out.suffix + ".part")
    started = time.perf_counter()
    count = 0
    with partial.open("w", encoding="utf-8") as out:
        for start in range(0, len(rows), args.batch_size):
            group = rows[start : start + args.batch_size]
            records = generate_batch(group, args.data.parent, processor, model)
            for row, record in zip(group, records, strict=True):
                for obj in unpack(row, record):
                    out.write(json.dumps(obj) + "\n")
                    count += 1
            out.flush()
            print(f"Generated {start + len(group)}/{len(rows)}", flush=True)
    partial.replace(args.out)
    print(
        f"Wrote {count} predictions to {args.out} in {time.perf_counter()-started:.2f} s"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "predict"])
    parser.add_argument("--model", default="models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument(
        "--layout", choices=["single", "independent", "packed"], default="single"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--batch-size", type=int, default=4, help="Inference batch size"
    )
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--visual-tokens", type=int, default=160)
    parser.add_argument(
        "--min-visual-tokens", type=int, default=64, help="Inference only"
    )
    args = parser.parse_args()
    if (
        min(args.steps, args.accum, args.batch_size) < 1
        or (args.limit is not None and args.limit < 1)
        or not 64 <= args.min_visual_tokens <= args.visual_tokens
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        parser.error(
            "Use positive counts and learning rate; minimum image budget is 64 tokens"
        )
    if args.mode == "train" and args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose an empty adapter output directory")
    if args.mode == "train" and args.adapter:
        parser.error("--adapter is for prediction only")
    if args.mode == "train" and args.min_visual_tokens != 64:
        parser.error("--min-visual-tokens is for prediction only")
    if args.mode == "train" and args.layout == "independent" and args.accum % 2:
        parser.error("Use even --accum to keep both sides in the same update")
    rows = [
        json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines()
    ][: args.limit]
    if not rows:
        parser.error("Empty dataset")
    if args.layout != "single":
        groups = pairs(rows)
        if args.layout == "packed":
            rows = [pack(group) for group in groups]
        else:
            rows = [row for group in groups for row in group]
    for row in rows:
        if not (args.data.parent / row["image"]).is_file():
            parser.error(f"Missing {row['image']}. Run fetch_images.py first.")
    torch.manual_seed(args.seed)
    processor, model, dtype = load(args)
    if args.mode == "train":
        train(args, rows, processor, model, dtype)
    else:
        predict(args, rows, processor, model)


if __name__ == "__main__":
    main()
