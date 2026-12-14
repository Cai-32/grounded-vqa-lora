"""Extract just the selected images from the official local or remote GQA ZIP."""

import argparse
import binascii
import io
import json
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

URL = "https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip"
_local = threading.local()


def session():
    if not hasattr(_local, "client"):
        _local.client = requests.Session()
    return _local.client


def byte_range(start, end):
    for attempt in range(4):
        try:
            # Distinct URLs keep intermediate HTTP caches from mixing byte ranges.
            with session().get(
                URL,
                params=(
                    {"range": f"{start}-{end}", "try": attempt}
                    if attempt
                    else {"range": f"{start}-{end}"}
                ),
                headers={
                    "Range": f"bytes={start}-{end}",
                    "Accept-Encoding": "identity",
                },
                timeout=(20, 70),
                stream=True,
            ) as response:
                response.raise_for_status()
                header = response.headers.get("Content-Range", "")
                if response.status_code != 206 or not header.startswith(
                    f"bytes {start}-{end}/"
                ):
                    raise ValueError(
                        "Server did not return the requested byte range; use --archive"
                    )
                data = response.content
                if len(data) != end - start + 1:
                    raise ValueError("Incomplete range")
                return data, int(header.split("/")[-1])
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


class RemoteDirectory(io.RawIOBase):
    """Seekable view for zipfile to read only the central directory."""

    def __init__(self, cache):
        self.pos = 0
        known = list(cache.glob("index-*"))
        if len(known) == 1 and known[0].name[6:].isdigit():
            self.size = int(known[0].name[6:])
        else:
            _, self.size = byte_range(0, 0)
        self.cache = cache / f"index-{self.size}"
        self.cache.mkdir(parents=True, exist_ok=True)

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        pos = (0, self.pos, self.size)[whence] + off
        if pos < 0:
            raise OSError("Negative seek")
        self.pos = pos
        return pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos + n)
        chunks = []
        while self.pos < end:
            last = min(self.pos + (2 << 20), end) - 1
            path = self.cache / f"{self.pos}-{last}.bin"
            if path.is_file() and path.stat().st_size == last - self.pos + 1:
                block = path.read_bytes()
            else:
                block = byte_range(self.pos, last)[0]
                path.write_bytes(block)
            chunks.append(block)
            self.pos = last + 1
        return b"".join(chunks)


def remote_member(info, size):
    off = info.header_offset
    end = min(
        size - 1, off + 30 + len(info.filename.encode()) + 256 + info.compress_size
    )
    block, _ = byte_range(off, end)
    if block[:4] != b"PK\x03\x04":
        raise ValueError("Invalid local ZIP header")
    name_len, extra_len = struct.unpack_from("<HH", block, 26)
    start = 30 + name_len + extra_len
    raw = block[start : start + info.compress_size]
    if len(raw) != info.compress_size:
        raw, _ = byte_range(off + start, off + start + info.compress_size - 1)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(raw, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError("Unsupported ZIP compression")
    if len(raw) != info.file_size or binascii.crc32(raw) != info.CRC:
        raise ValueError("Image checksum mismatch")
    return raw


def fetch_verified_image(iid, info, size):
    # The original Visual Genome hosts often serve byte-identical JPEGs.
    if iid.isdigit():
        for folder in ("VG_100K_2", "VG_100K"):
            try:
                url = f"https://cs.stanford.edu/people/rak248/{folder}/{iid}.jpg"
                with session().get(url, timeout=(12, 20)) as response:
                    if response.ok and binascii.crc32(response.content) == info.CRC:
                        return response.content
            except requests.RequestException:
                continue
    return remote_member(info, size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    p.add_argument("--archive", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    jobs = {}
    for split in args.splits:
        for line in (
            (args.root / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        ):
            row = json.loads(line)
            jobs[row["image_id"]] = tuple(row["size"])
    dest = args.root / "images"
    dest.mkdir(exist_ok=True)
    remote = None if args.archive else RemoteDirectory(args.root / "raw")
    with zipfile.ZipFile(args.archive or remote) as z:
        infos = {
            Path(i.filename).stem: i
            for i in z.infolist()
            if i.filename.lower().endswith(".jpg")
            and not Path(i.filename).name.startswith("._")
        }

        def fetch(entry):
            iid, dims = entry
            output = dest / f"{iid}.jpg"
            info = infos[iid]
            if output.is_file() and binascii.crc32(output.read_bytes()) == info.CRC:
                return
            data = (
                fetch_verified_image(iid, info, remote.size) if remote else z.read(info)
            )
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                if image.size != dims:
                    raise ValueError(
                        f"{iid}: image dimensions {image.size} differ from annotation {dims}"
                    )
            temp = output.with_suffix(".part")
            temp.write_bytes(data)
            temp.replace(output)

        failed = []
        with ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(fetch, entry): entry[0] for entry in jobs.items()}
            for i, future in enumerate(as_completed(futures), 1):
                try:
                    future.result()
                except (OSError, ValueError, KeyError) as error:
                    failed.append(f"{futures[future]} ({type(error).__name__})")
                if i % 25 == 0 or i == len(jobs):
                    print(f"Verified {i-len(failed)}/{len(jobs)} images", flush=True)
        if failed:
            raise RuntimeError("Retry unavailable images: " + ", ".join(failed))


if __name__ == "__main__":
    main()
