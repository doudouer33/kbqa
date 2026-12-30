"""Read-only full index file check, separate from document-frequency access."""
import sys
import subprocess
from pathlib import Path
from time import perf_counter

from .common import G1, INDEX, implementation, read, require, roots, seal, sealed, stamp, verify


def check(work):
    lock = work/"index_check.json"
    pf = sealed(work/"preflight.json")
    root = Path(read(G1/"bm25/manifest.json")["config"]["index_path"]).parent
    verify(root/"index.sha256", INDEX)
    verify(root/"identity.json", pf["index"]["identity"])
    names = [line.split()[1] for line in (root/"index.sha256").read_text().splitlines()]
    require(all(Path(x).parent == Path("index") for x in names), "index manifest paths")
    require(set(names) == {str(p.relative_to(root)) for p in (root/"index").iterdir()
                           if p.name != "write.lock"}, "index members")
    stat = {name: [(root/name).stat().st_size, (root/name).stat().st_mtime_ns] for name in names}
    code = implementation("index_check.py")
    if lock.is_file():
        obj = sealed(lock)
        require(stat == obj["files"] and obj["implementation"] == code, "index files changed")
        return
    now, start = stamp(), perf_counter()
    subprocess.run(["sha256sum", "--check", "--status", "index.sha256"], cwd=root, check=True)
    print("Lucene hashes passed", len(stat), sum(x[0] for x in stat.values()))
    seal(lock, dict(files=stat, manifest=INDEX, start=now, end=stamp(), implementation=code,
                    seconds=perf_counter()-start))


if __name__ == "__main__":
    check(roots(sys.argv[1])[0])
