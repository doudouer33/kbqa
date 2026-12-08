"""Single request adapters for the legacy ES index and OpenAI completions."""

import json
import time
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener

from .evaluate import ANSWER_PREFIX, extract_answer, score

CORPUS = "HotpotQA Wikipedia abstracts (enwiki-20171001)"
ES_QUERY = dict(field="paragraph_text", type="match", sort="_score (Elasticsearch default)")
PROMPT_VERSION = "g0-en-v4-two-lines"
SYSTEM_PROMPT = (
    "Answer the question using the provided passages. Write exactly two lines in this order:\n"
    "Reasoning: <one brief sentence>\n"
    f"{ANSWER_PREFIX} <answer>\n"
    "Replace the placeholders. Start each label on its own line and stop after the answer."
)
DECODING = dict(temperature=0, top_p=1, n=1, stream=False)


class ServiceError(Exception):
    def __init__(self, message, response_body=None):
        super().__init__(message)
        self.response_body = response_body


def reject_nonfinite(value):
    raise ValueError(f"non-finite JSON value {value}")


def request_json(url, payload, timeout, api_key=None):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload, allow_nan=False).encode() if payload is not None else None
    request = Request(url, data=data, headers=headers)
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
            return json.load(response, parse_constant=reject_nonfinite)
    except HTTPError as error:
        try:
            body = error.read().decode("utf-8", errors="replace")
        except (OSError, HTTPException):
            body = None
        raise ServiceError(f"HTTP {error.code}", body) from error
    except (OSError, HTTPException, ValueError) as error:
        reason = type(error.reason).__name__ if isinstance(error, URLError) else type(error).__name__
        raise ServiceError(reason) from error


class Elasticsearch:
    def __init__(self, url, index, index_uuid, timeout, request=request_json):
        self.url = f"{url.rstrip('/')}/{quote(index, safe='')}"
        self.index = index
        self.index_uuid = index_uuid
        self.timeout = timeout
        self.request = request

    def verify_index(self):
        result = self.request(f"{self.url}/_settings?flat_settings=true", None, self.timeout)
        try:
            uuid = result[self.index]["settings"]["index.uuid"]
        except (KeyError, TypeError) as error:
            raise ServiceError("ES did not return a concrete index UUID") from error
        if uuid != self.index_uuid:
            raise ServiceError(f"ES index UUID is {uuid!r}, expected {self.index_uuid!r}")

    def search(self, question, limit):
        query = dict(size=limit, _source=["id", "title", "paragraph_text"],
                     query={"match": {ES_QUERY["field"]: question}})
        result = self.request(f"{self.url}/_search?allow_partial_search_results=false", query, self.timeout)
        try:
            if result["timed_out"] or result["_shards"]["failed"]:
                raise ServiceError("ES returned timed-out or partial hits")
            return [
                dict(id=hit["_source"]["id"], backend_id=hit["_id"], title=hit["_source"]["title"],
                     text=hit["_source"]["paragraph_text"], score=hit["_score"], rank=rank)
                for rank, hit in enumerate(result["hits"]["hits"], 1)
            ]
        except (KeyError, TypeError) as error:
            raise ServiceError("ES response is missing hit metadata") from error


def prompt_messages(question, paragraphs):
    passages = "\n\n".join(
        f"Passage {position}\nTitle: {hit['title']}\n{hit['text']}"
        for position, hit in enumerate(paragraphs, 1)
    )
    return [
        dict(role="system", content=SYSTEM_PROMPT),
        dict(role="user", content=f"{passages}\n\nQuestion: {question}"),
    ]


def load_tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def chat_token_ids(tokenizer, messages):
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True,
    )
    return list(encoded["input_ids"])


def token_count(value):
    return value if type(value) is int and value >= 0 else None


class OpenAIReader:
    def __init__(self, config, tokenizer, max_tokens, timeout, api_key=None, request=request_json):
        self.config = config
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.api_key = api_key
        self.request = request

    def observe(self, question, paragraphs):
        messages = prompt_messages(question["question"], paragraphs)
        ids = chat_token_ids(self.tokenizer, messages)
        row = dict(
            messages=messages, prompt_token_ids=ids, prompt_tokens=len(ids), input_tokens=None, output_tokens=None,
            engine_input_tokens=None, cached_input_tokens=None, token_check="not_requested",
            request_started_at=None, request_seconds=None, response_id=None, response_model=None,
            system_fingerprint=None, finish_reason=None, usage=None, prediction=None,
            extracted_answer=None, acc=None, em=None, f1=None, error=None, status="input_overflow",
            raw_response=None, error_response_body=None,
        )
        if len(ids) + self.max_tokens > self.config["context_limit"]:
            return row

        payload = dict(model=self.config["model"], prompt=ids, max_tokens=self.max_tokens, **DECODING)
        row.update(request_started_at=time.time(), token_check="missing")
        start = time.monotonic()
        try:
            result = self.request(
                f"{self.config['url'].rstrip('/')}/completions", payload, self.timeout, self.api_key,
            )
        except ServiceError as error:
            row.update(status="api_error", error=str(error), error_response_body=error.response_body)
            return row
        finally:
            row["request_seconds"] = time.monotonic() - start

        row["raw_response"] = result
        if not isinstance(result, dict):
            row.update(status="api_error", error="invalid completions response")
            return row
        usage = result.get("usage")
        row.update(response_id=result.get("id"), response_model=result.get("model"),
                   system_fingerprint=result.get("system_fingerprint"), usage=usage)
        if isinstance(usage, dict):
            row["engine_input_tokens"] = token_count(usage.get("prompt_tokens"))
            row["output_tokens"] = token_count(usage.get("completion_tokens"))
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                row["cached_input_tokens"] = token_count(details.get("cached_tokens"))
        if row["engine_input_tokens"] is not None:
            row["token_check"] = "match" if row["engine_input_tokens"] == len(ids) else "mismatch"
        try:
            choice, = result["choices"]
            text, finish = choice["text"], choice["finish_reason"]
            if not isinstance(text, str):
                raise ValueError("completion text must be a string")
        except (KeyError, TypeError, ValueError):
            row.update(status="api_error", error="invalid completion choice")
            return row

        row.update(prediction=text, finish_reason=finish)
        if row["response_model"] != self.config["model"]:
            row.update(status="api_error", error="missing or unexpected response model")
            return row
        if row["token_check"] == "mismatch":
            row["status"] = "token_mismatch"
            return row
        row["input_tokens"] = len(ids)
        if finish == "length":
            row["status"] = "truncated"
        elif finish != "stop":
            row["status"] = "abnormal_finish"
        else:
            answer = extract_answer(text)
            row.update(extracted_answer=answer, status="format_error")
            if answer is not None:
                row.update(status="ok", **score(answer, question["answers"]))
        return row
