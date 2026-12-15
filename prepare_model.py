"""Fetch the pinned, official base model with resumable verified downloads."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen

REPO = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
DIRECTORY = Path(__file__).resolve().parent / "models" / "Qwen2.5-1.5B"
WEIGHT = "model.safetensors"
SIZE = 3087467144
SHA256 = "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796"
# Git blob IDs and lengths from the same official revision as the weight digest.
OFFICIAL_FILES = {
    "LICENSE": ("6634c8cc3133b3848ec74b9f275acaaa1ea618ab", 11343),
    "config.json": ("169d606d5cf502a5628a52381586679a6d0caaab", 684),
    "generation_config.json": ("cbbb3133034e192527e5321b4c679154e4819ab8", 138),
    "merges.txt": ("20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0", 1671839),
    "tokenizer.json": ("443909a61d429dff23010e5bddd28ff530edda00", 7031645),
    "tokenizer_config.json": ("ba7e4c5637b9732dadcd66286ce48334e8b31e9e", 7228),
    "vocab.json": ("4783fe10ac3adce15ac8f358ef5462739852c569", 2776833),
}
SMALL = tuple(OFFICIAL_FILES)
CHUNK = 64 * 1024 * 1024


def digest(path, git_blob=False):
    with path.open("rb") as stream:
        if not git_blob:
            return hashlib.file_digest(stream, "sha256").hexdigest()
        checksum = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        while data := stream.read(1024 * 1024):
            checksum.update(data)
        return checksum.hexdigest()


def fetch(name, path, size, start=0, ranged=False):
    for attempt in range(5):
        try:
            have = path.stat().st_size if path.exists() else 0
            if have == size:
                return
            if have > size:
                path.unlink()
                have = 0
            first, last = start + have, start + size - 1
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
            headers = {"User-Agent": "HalluScope/1.0", "Accept-Encoding": "identity"}
            if ranged or have:
                headers["Range"] = f"bytes={first}-{last}"
                url += f"?range={first}-{last}"
            with urlopen(Request(url, headers=headers), timeout=90) as response:
                if ranged or have:
                    content_range = response.headers.get("Content-Range", "")
                    if response.status != 206 or not content_range.startswith(f"bytes {first}-{last}/"):
                        raise OSError(f"Server did not honor the byte range: {content_range}")
                with path.open("ab" if have else "wb") as output:
                    shutil.copyfileobj(response, output, 1024 * 1024)
            if path.stat().st_size == size:
                return
            raise OSError(f"Incomplete download of {name}")
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def prepare():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    marker = DIRECTORY / "halluscope-source.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved.get("model_id") == REPO and saved.get("revision") == REVISION and saved.get("sha256") == SHA256 and all(
            (DIRECTORY / name).is_file() and (DIRECTORY / name).stat().st_size == data["size"]
            and (DIRECTORY / name).stat().st_mtime_ns == data["mtime_ns"]
            for name, data in saved.get("files", {}).items()
        ) and set(saved.get("files", {})) == {*SMALL, WEIGHT}:
            print("Verified local Qwen checkpoint is ready.", flush=True)
            return
    for name, (checksum, length) in OFFICIAL_FILES.items():
        path = DIRECTORY / name
        if path.exists() and digest(path, True) == checksum:
            continue
        part = DIRECTORY / (name + ".partial")
        fetch(name, part, length)
        if digest(part, True) != checksum:
            part.unlink()
            raise ValueError(f"Git content hash mismatch for {name}. Run again to retry.")
        part.replace(path)
    target = DIRECTORY / WEIGHT
    if not target.exists() or digest(target) != SHA256:
        parts = DIRECTORY / ".parts"
        parts.mkdir(exist_ok=True)
        offsets = range(0, SIZE, CHUNK)
        def download(offset):
            fetch(WEIGHT, parts / str(offset), min(CHUNK, SIZE - offset), offset, True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            for count, _ in enumerate(pool.map(download, offsets), 1):
                print(f"Checkpoint segments ready: {count}/{len(offsets)}", flush=True)
        assembled = DIRECTORY / (WEIGHT + ".partial")
        with assembled.open("wb") as output:
            for offset in offsets:
                with (parts / str(offset)).open("rb") as part:
                    shutil.copyfileobj(part, output, 4 * 1024 * 1024)
        if digest(assembled) != SHA256:
            for offset in offsets:
                (parts / str(offset)).unlink()
            assembled.unlink()
            raise ValueError("Model SHA-256 mismatch. Run again to redownload.")
        assembled.replace(target)
        for offset in offsets:
            (parts / str(offset)).unlink()
        parts.rmdir()
    stats = {name: {"size": (DIRECTORY / name).stat().st_size,
                    "mtime_ns": (DIRECTORY / name).stat().st_mtime_ns}
             for name in (*SMALL, WEIGHT)}
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(model_id=REPO, revision=REVISION, sha256=SHA256, files=stats), indent=2))
    os.replace(tmp, marker)
    print("Official Qwen weights and tokenizer verified.", flush=True)


if __name__ == "__main__":
    prepare()
