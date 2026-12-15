"""A800 CPU orchestrator. No Reader records, references or scores outside the token IDs."""
import json
import sys
import time
import zlib
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from judge_run import MODEL, execute, identity, require, save

BASE = "http://127.0.0.1:8003"


def request(path, payload=None):
    data = json.dumps(payload).encode() if payload else None
    req = Request(BASE+path, data=data, headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=30) as response:
        return response.read().decode()


def verify(probe):
    request("/health")
    models = json.loads(request("/v1/models"))
    version = json.loads(request("/version"))
    cache = [r for r in request("/metrics").splitlines() if r.startswith("vllm:cache_config_info")]
    require([(r["id"], r["max_model_len"]) for r in models["data"]] == [(MODEL, 32768)]
            and version["version"] == "0.6.1.post1" and len(cache) == 1
            and 'enable_prefix_caching="False"' in cache[0], "unexpected service")
    tokens = json.loads(request("/tokenize", probe["request"]))["tokens"]
    require(tokens == probe["ids"], "tokenizer mismatch")
    save(Path(f"service-{time.time_ns()}.json"), dict(models=models, version=version, cache=cache,
                                                       tokens=tokens, match=True))


def main():
    job = json.loads(zlib.decompress(Path("work.zlib").read_bytes()))
    req = {u: dict(judge_id=u, prompt=p, input_tokens=len(p)) for u, p in job.pop("prompts").items()}
    diagnostic = [[req[u] for u in job[k]] for k in ("smoke", "probe")]
    require(len(req) == 16019 and [len(s) for s in diagnostic] == [10, 160], "input counts")
    require(job["config"]["judge"]["url"] == BASE+"/v1", "wrong service")
    print("verified", len(req), identity(job["config_id"]), sys.version)
    if len(sys.argv) == 2:
        verify(job["token_check"])
        execute(Path("."), int(sys.argv[1]), job, req, diagnostic)


if __name__ == "__main__":
    main()
