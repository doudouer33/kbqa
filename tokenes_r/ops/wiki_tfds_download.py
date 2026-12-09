"""Download and verify the official prepared TFDS Wikipedia snapshot."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import urlopen

BUCKET = "tfds-data"
SNAPSHOT = "20230601.en"
VERSION = "1.0.0"
BASE = "https://storage.googleapis.com"
PREFIX = f"datasets/wikipedia/{SNAPSHOT}/{VERSION}/"
SHARDS = 256
ARTICLES = 6_672_479
OBJECTS_SHA256 = "dff97977cbbebcb133f73d4a2e6c00888a782707daa39b4f71c220f56df3e3f0"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing artifact differs: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(content)
    temporary.replace(path)


def shard_name(ordinal):
    return f"wikipedia-train.tfrecord-{ordinal:05d}-of-{SHARDS:05d}"


def objects(root, *, online=False):
    listing = root / "source-objects.json"
    if not listing.exists() and online:
        query = urlencode({"prefix": PREFIX, "fields": "nextPageToken,items(name,generation,size,md5Hash,crc32c)"})
        with urlopen(f"{BASE}/storage/v1/b/{BUCKET}/o?{query}", timeout=30) as response:
            metadata = json.load(response)
        if metadata.get("nextPageToken"):
            raise ValueError("Incomplete GCS listing")
        rows = sorted(metadata["items"], key=lambda row: row["name"])
        content = (json.dumps(rows, indent=2, sort_keys=True) + "\n").encode()
        if hashlib.sha256(content).hexdigest() != OBJECTS_SHA256:
            raise ValueError("Unexpected official object generations or checksums")
        publish(listing, content)
    if sha256(listing) != OBJECTS_SHA256:
        raise ValueError("Unexpected stored object manifest")
    return json.loads(listing.read_text())


def verify(path, obj):
    if path.stat().st_size != int(obj["size"]):
        raise ValueError(f"Incorrect object length: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False)).digest()
    if digest != base64.b64decode(obj["md5Hash"], validate=True):
        raise ValueError(f"Incorrect GCS MD5: {path}")


def download(root, workers):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / "download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = root / "raw"
        raw.mkdir(exist_ok=True)
        rows = objects(root, online=True)

        def fetch(obj):
            name = Path(obj["name"]).name
            target = raw / name
            if target.exists():
                verify(target, obj)
            else:
                partial = raw / f"{name}.part"
                if partial.exists() and partial.stat().st_size >= int(obj["size"]):
                    try:
                        verify(partial, obj)
                    except ValueError:
                        with NamedTemporaryFile(dir=raw, prefix=f"{name}.invalid.", delete=False) as invalid:
                            partial.replace(invalid.name)
                        print(f"Retained invalid partial as {Path(invalid.name).name}", flush=True)
                url = f'{BASE}/{BUCKET}/{obj["name"]}?generation={obj["generation"]}'
                for attempt in range(6):
                    if partial.exists() and partial.stat().st_size == int(obj["size"]):
                        break
                    try:
                        subprocess.run(
                            ["curl", "--fail", "--silent", "--show-error", "--retry", "2",
                             "--connect-timeout", "15", "--speed-time", "90", "--speed-limit", "8192",
                             "--continue-at", "-", url, "--output", str(partial)],
                            check=True,
                        )
                        break
                    except subprocess.CalledProcessError as error:
                        if attempt == 5:
                            raise
                        print(f"Retrying {name} from current bytes after curl exit {error.returncode}", flush=True)
                        sleep(2 ** attempt)
                verify(partial, obj)
                partial.rename(target)
                print(f"Verified {name}", flush=True)
            return f"{sha256(target)}  raw/{name}\n"

        failures = []
        hashes = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            jobs = {executor.submit(fetch, obj): obj["name"] for obj in rows}
            for job in as_completed(jobs):
                name = jobs[job]
                try:
                    hashes[name] = job.result()
                except (OSError, ValueError, subprocess.CalledProcessError) as error:
                    print(f"Failed {name}: {error}", flush=True)
                    failures.append(name)
        if failures:
            raise RuntimeError(f"{len(failures)} objects need recovery. See the download log.")
        publish(root / "source-sha256.txt", "".join(hashes[obj["name"]] for obj in rows).encode())
        print(f"Verified {len(rows)} official objects", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    download(args.root, args.workers)
