"""Fetch a pinned Qwen snapshot and verify each file against the HF manifest."""

import argparse
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REPO = "Qwen/Qwen3-VL-2B-Instruct"
REV = "89644892e4d85e24eaac8bacfd4f463576704203"
MODEL_DIR = Path("models/Qwen3-VL-2B-Instruct")


def verified(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    if "lfs" in item:
        digest = hashlib.sha256()
        expected = item["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(f"blob {item['size']}\0".encode())
        expected = item["blobId"]
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def large_file(item, target, urls, workers):
    chunk_size = 16 << 20
    parts = target.with_name(target.name + ".chunks")
    parts.mkdir(exist_ok=True)
    starts = list(range(0, item["size"], chunk_size))
    prefix = target.with_suffix(target.suffix + ".part")
    if prefix.is_file():
        with prefix.open("rb") as source:
            for start in starts:
                if start + chunk_size > prefix.stat().st_size:
                    break
                part = parts / str(start)
                if not part.exists():
                    source.seek(start)
                    part.write_bytes(source.read(chunk_size))

    def one(start):
        end = min(start + chunk_size, item["size"]) - 1
        part = parts / str(start)
        if part.is_file() and part.stat().st_size == end - start + 1:
            return
        for attempt in range(6):
            try:
                source = urls[(start // chunk_size + attempt) % len(urls)]
                span = f"{start}-{end}"
                with requests.get(
                    source,
                    params={"range": span},
                    headers={"Range": "bytes=" + span},
                    stream=True,
                    timeout=(25, 75),
                ) as result:
                    result.raise_for_status()
                    if (
                        result.headers.get("Content-Range", "")
                        != f"bytes {span}/{item['size']}"
                    ):
                        raise ValueError("Server returned the wrong range")
                    with part.open("wb") as out:
                        for block in result.iter_content(1 << 20):
                            out.write(block)
                if part.stat().st_size != end - start + 1:
                    raise ValueError("Short model segment")
                return
            except (ValueError, requests.RequestException):
                if attempt == 5:
                    raise RuntimeError(
                        f"Failed to fetch model range {start}-{end}"
                    ) from None
                time.sleep(2)

    with ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(one, starts), 1):
            if n % 16 == 0:
                print(f"Model segments {n}/{len(starts)}", flush=True)
    assembled = target.with_suffix(".assemble")
    with assembled.open("wb") as out:
        for start in starts:
            with (parts / str(start)).open("rb") as segment:
                shutil.copyfileobj(segment, out, 1 << 20)
    if not verified(assembled, item):
        raise ValueError("Assembled model failed SHA-256 verification")
    assembled.replace(target)
    for start in starts:
        (parts / str(start)).unlink()
    parts.rmdir()
    prefix.unlink(missing_ok=True)
    print(f"Verified {target.name} ({item['size']:,} bytes)", flush=True)


def download(item, folder, workers):
    name = item["rfilename"]
    target = folder / name
    if verified(target, item):
        return
    partial = target.with_suffix(target.suffix + ".part")
    urls = [
        f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",
        f"https://modelscope.cn/models/{REPO}/resolve/master/{name}",
    ]
    if item["size"] > 256 << 20 and workers > 1:
        return large_file(item, target, urls, workers)
    for attempt in range(6):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == item["size"] and verified(partial, item):
                partial.replace(target)
                return
            if offset >= item["size"]:
                partial.unlink()
                offset = 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(
                urls[attempt % 2], headers=headers, stream=True, timeout=(20, 90)
            ) as response:
                response.raise_for_status()
                append = response.status_code == 206
                if append and not response.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-"
                ):
                    raise ValueError("Unexpected byte range")
                with partial.open("ab" if append else "wb") as out:
                    for chunk in response.iter_content(1 << 20):
                        out.write(chunk)
            if not verified(partial, item):
                raise ValueError("File incomplete or checksum mismatch")
            partial.replace(target)
            print(f"Verified {name} ({item['size']:,} bytes)", flush=True)
            return
        except (requests.RequestException, ValueError) as error:
            print(f"{name}: attempt {attempt + 1}: {type(error).__name__}", flush=True)
            if attempt == 5:
                raise RuntimeError(f"Could not verify {name}") from None
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=MODEL_DIR)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lock = Path(__file__).with_name("model_files.json")
    if lock.is_file():
        manifest = json.loads(lock.read_text(encoding="utf-8"))
    else:
        api = f"https://huggingface.co/api/models/{REPO}"
        for attempt in range(5):
            try:
                endpoint = api + (f"/revision/{REV}" if attempt % 2 else "")
                response = requests.get(
                    endpoint, params={"blobs": "true"}, timeout=(20, 60)
                )
                response.raise_for_status()
                manifest = response.json()
                if manifest["sha"] != REV:
                    raise ValueError("Unexpected head revision")
                manifest = {"sha": REV, "siblings": manifest["siblings"]}
                lock.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                break
            except (ValueError, requests.RequestException):
                if attempt == 4:
                    raise
                time.sleep(2)
    if manifest["sha"] != REV:
        raise ValueError("Unexpected model revision")
    items = [f for f in manifest["siblings"] if not f["rfilename"].startswith(".")]
    for item in sorted(items, key=lambda f: f["size"]):
        download(item, args.out, args.workers)
    (args.out / "REVISION").write_text(REV + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
