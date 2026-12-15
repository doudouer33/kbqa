"""Bounded HTTP clients over the verified local 14B tunnel."""
import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from http.client import HTTPConnection, HTTPException
from threading import local
from urllib.parse import urlsplit

_client = local()


def submit(index, prompt, options, timeout, endpoint):
    start = time.time()
    raw = error = None
    if not hasattr(_client, "connection"):
        url = urlsplit(endpoint)
        _client.connection = HTTPConnection(url.hostname, url.port, timeout=timeout)
        _client.path = url.path + "/completions"
    conn = _client.connection
    try:
        conn.request("POST", _client.path, json.dumps(dict(options, prompt=prompt), separators=(",", ":")),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise HTTPException(f"HTTP {response.status}: {body[:200]!r}")
        raw = json.loads(body)
    except (OSError, HTTPException, ValueError) as exc:
        conn.close()
        error = str(exc)
    return dict(index=index, started=start, seconds=time.time()-start, response=raw, error=error)


def stream(prompts, options, workers, deadline, timeout, endpoint):
    pending = iter(enumerate(prompts))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = set()
        while True:
            while len(active) < workers and time.time()+timeout+5 < deadline:
                item = next(pending, None)
                if item is None:
                    break
                active.add(pool.submit(submit, *item, options, timeout, endpoint))
            if not active:
                break
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
