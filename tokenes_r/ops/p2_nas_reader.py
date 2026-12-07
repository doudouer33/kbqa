"""Run the P2 Reader with its private writable paths on NAS."""

import argparse
import hashlib
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import runpy
import sys
import tempfile


DUMP_MODULE = "vllm.worker.model_runner_base"
DUMP_PATH = b'filename = f"/tmp/err_{func.__name__}_input_{timestamp}.pkl"'


class DumpLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, name, path, expected_hash, dump_dir):
        super().__init__(name, path)
        self.expected_hash = expected_hash
        self.dump_dir = dump_dir

    def get_code(self, fullname):
        source = self.get_data(self.path)
        if hashlib.sha256(source).hexdigest() != self.expected_hash or source.count(DUMP_PATH) != 1:
            raise ImportError("The vLLM exception dump source differs from the audited version")
        replacement = (
            f"filename = {str(self.dump_dir)!r} + "
            'f"/err_{func.__name__}_input_{timestamp}.pkl"'
        ).encode()
        return self.source_to_code(source.replace(DUMP_PATH, replacement), self.path)


class DumpFinder(importlib.abc.MetaPathFinder):
    def __init__(self, expected_hash, dump_dir):
        self.expected_hash = expected_hash
        self.dump_dir = dump_dir

    def find_spec(self, fullname, path=None, target=None):
        if fullname != DUMP_MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            raise ImportError("The audited vLLM module could not be located")
        spec.loader = DumpLoader(fullname, spec.origin, self.expected_hash, self.dump_dir)
        return spec


def prepare(nas_root, run_dir):
    nas_root = nas_root.resolve(strict=True)
    run_dir = run_dir.resolve(strict=True)
    if run_dir == nas_root or not run_dir.is_relative_to(nas_root):
        raise ValueError("The Reader run directory must be a child of the NAS root")
    paths = {
        "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp",
        "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config", "XDG_DATA_HOME": "data",
        "VLLM_CACHE_ROOT": "cache/vllm", "VLLM_RPC_BASE_PATH": "tmp",
        "TRITON_CACHE_DIR": "cache/triton", "TORCHINDUCTOR_CACHE_DIR": "cache/inductor",
        "TORCH_HOME": "cache/torch", "CUDA_CACHE_PATH": "cache/cuda",
        "HF_HOME": "cache/huggingface", "NCCL_DEBUG_FILE": "logs/nccl.log",
    }
    for key, name in paths.items():
        path = run_dir / name
        directory = path.parent if key == "NCCL_DEBUG_FILE" else path
        if not directory.resolve().is_relative_to(run_dir):
            raise ValueError(f"Reader path escapes the NAS run directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ["PROMETHEUS_MULTIPROC_DIR"] = str(run_dir / "tmp" / "prometheus")
    prometheus_dir = Path(os.environ["PROMETHEUS_MULTIPROC_DIR"])
    dump_dir = run_dir / "dumps"
    for directory in (prometheus_dir, dump_dir):
        if not directory.resolve().is_relative_to(run_dir):
            raise ValueError(f"Reader path escapes the NAS run directory: {directory}")
        directory.mkdir(exist_ok=True)
    os.chdir(run_dir)
    tempfile.tempdir = None
    sys.dont_write_bytecode = True
    return dump_dir


def check(dump_dir):
    from vllm.worker.model_runner_base import dump_input_when_exception

    @dump_input_when_exception()
    def nas_preflight():
        raise RuntimeError("synthetic NAS dump probe")

    try:
        nas_preflight()
    except RuntimeError as error:
        if "synthetic NAS dump probe" not in str(error) or str(dump_dir) not in str(error):
            raise
    else:
        raise AssertionError("Expected the synthetic exception")
    with tempfile.TemporaryDirectory() as path:
        if Path(path).parent != Path(os.environ["TMPDIR"]):
            raise AssertionError("The temporary directory escaped NAS")
    print("NAS exception dump and Python temporary directory verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nas-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dump-source-sha256", required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("server_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    os.umask(0o077)
    dump_dir = prepare(args.nas_root, args.run_dir)
    sys.meta_path.insert(0, DumpFinder(args.dump_source_sha256, dump_dir))
    if args.check:
        check(dump_dir)
        return
    server_args = args.server_args
    if server_args[:1] == ["--"]:
        server_args = server_args[1:]
    if "--enable-prefix-caching" in server_args:
        parser.error("This P2 retry uses prefix caching disabled")
    sys.argv = ["vllm.entrypoints.openai.api_server", "--disable-frontend-multiprocessing", *server_args]
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")


if __name__ == "__main__":
    main()
