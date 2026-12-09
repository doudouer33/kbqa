"""Verify frozen G1 cache prefixes against the existing Reader on CPU."""

import argparse
import json
from pathlib import Path

from ..adapters import DECODING, PROMPT_VERSION, OpenAIReader, chat_token_ids, load_tokenizer, prompt_messages
from ..data import question_key
from ..evaluate import P3_SCORING_POLICY, p3_score_observation
from ..frames_gate0 import sha256
from ..g0 import tokenizer_identity
from ..g1_retrieval import KS, read_sample, reader_prefix
from ..g1_samples import jsonl
from ..storage import export_json


def check(args):
    _, questions = read_sample(args.sample)
    records = list(jsonl(args.retrieval))
    if [question_key(q) for q in questions] != [question_key(r) for r in records]:
        raise ValueError("Cache keys differ from the fixed question list")
    config = json.loads(args.p3_manifest.read_text())["config"]
    generation = config["generation"]
    decode = generation["decode"]
    if (config["prompt"]["version"] != PROMPT_VERSION or config["scoring_policy"] != P3_SCORING_POLICY
            or decode != dict(DECODING, max_tokens=256)):
        raise ValueError("V4 prompt, decoding or scoring differs from P3")

    results = {}
    for size, reader in generation["readers"].items():
        path = Path(reader["tokenizer"]["path"])
        if tokenizer_identity(path) != reader["tokenizer"]:
            raise ValueError(f"Tokenizer files differ from P3 for {size}")
        tokenizer = load_tokenizer(path)
        maxima = {str(k): 0 for k in (0, 64)}
        overflow = {str(k): 0 for k in (0, 64)}
        for q, record in zip(questions, records, strict=True):
            for k in (0, 64):
                paragraphs = reader_prefix(record, k)
                messages = prompt_messages(q["question"], paragraphs)
                size_tokens = len(chat_token_ids(tokenizer, messages))
                maxima[str(k)] = max(maxima[str(k)], size_tokens)
                overflow[str(k)] += size_tokens + decode["max_tokens"] > reader["context_limit"]

        q, record = next((q, record) for q, record in zip(questions, records) if q["dataset"] == "hotpotqa")

        def mocked_completion(url, payload, timeout, api_key):
            if ({key: payload[key] for key in decode} != decode
                    or payload["model"] != reader["model"] or timeout != generation["timeout_seconds"]):
                raise ValueError("Reader request differs from P3 settings")
            return dict(model=reader["model"], usage=dict(prompt_tokens=len(payload["prompt"]), completion_tokens=12),
                        choices=[dict(finish_reason="stop", text=f"Reasoning: Mock response.\nFinal answer: {q['answers'][0]}")])

        adapter = OpenAIReader(reader, tokenizer, decode["max_tokens"], generation["timeout_seconds"], request=mocked_completion)
        for k in KS:
            result = p3_score_observation(adapter.observe(q, reader_prefix(record, k)))
            if result["status"] != "ok" or result["acc"] != 1 or result["token_check"] != "match":
                raise ValueError(f"Cached prefix failed Reader mock for {size}, k={k}")
        results[size] = dict(release=reader["release"], tokenizer=reader["tokenizer"], questions=len(questions),
                             max_input_tokens=maxima, overflow=overflow, mock_budgets=KS)
    export_json(args.output, dict(prompt=PROMPT_VERSION, decode=decode, scoring=P3_SCORING_POLICY,
                                  retrieval_sha256=sha256(args.retrieval), readers=results, real_generation_calls=0))
    if any(any(reader["overflow"].values()) for reader in results.values()):
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sample", "retrieval", "p3-manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    check(parser.parse_args())


if __name__ == "__main__":
    main()
