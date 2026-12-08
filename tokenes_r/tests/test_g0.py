import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tokenes_r.adapters import Elasticsearch, OpenAIReader, ServiceError, prompt_messages
from tokenes_r.data import K, make_orders, question_key, sample_train
from tokenes_r.evaluate import P3_SCORING_POLICY, extract_answer, score, validate_gold, wilson_95
from tokenes_r.g0 import READERS, SCORING_POLICY, main, run_g0
from tokenes_r.storage import config_id, open_run


def fixture_question(qid):
    return dict(dataset="hotpotqa", split="train", qid=qid, question=f"Question {qid}?",
                answers=["Paris"], gold_titles=["Gold"])


def fixture_hits(count=K):
    return [
        dict(id=f"p{index}", title=f"Title {index}", text=f"Body {index}\nsecond line",
             score=10 - index, rank=index + 1)
        for index in range(count)
    ]


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        assert tokenize and add_generation_prompt and return_dict
        return {"input_ids": [101, *messages[-1]["content"].encode(), 102]}


class FakeSearch:
    def __init__(self, short_question=None):
        self.searches = Counter()
        self.verifications = 0
        self.short_question = short_question

    def verify_index(self):
        self.verifications += 1

    def search(self, question, limit):
        self.searches[question] += 1
        if question == self.short_question:
            return fixture_hits(limit - 1)
        return fixture_hits(limit)


def completion(payload, answer="Paris", finish="stop"):
    return dict(id="synthetic", model=payload["model"],
                choices=[dict(text=f"Brief reasoning.\nFinal answer: {answer}", finish_reason=finish)],
                usage=dict(prompt_tokens=len(payload["prompt"]), completion_tokens=5,
                           prompt_tokens_details=dict(cached_tokens=2)))


def reader_with(request, reader="7b", context_limit=32768):
    return OpenAIReader(dict(url="http://reader/v1", model=reader, context_limit=context_limit),
                        FakeTokenizer(), max_tokens=256, timeout=5, request=request)


class DataAndEvaluationTests(unittest.TestCase):
    def test_sampling_sorts_qids_and_preserves_raw_mapping(self):
        rows = [
            dict(_id=qid, question=f"question {qid}", answer="Paris",
                 supporting_facts=[["First", 0], ["First", 1], ["Second", 0]])
            for qid in ("c", "aa", "abc", "z", "b", "def")
        ]
        del rows[1]["supporting_facts"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "hotpot_train_v1.1.json"
            source.write_text(json.dumps(rows), encoding="utf-8")
            identity, questions = sample_train(source, 6)
            source.write_text(json.dumps(list(reversed(rows))), encoding="utf-8")
            reversed_identity, reversed_questions = sample_train(source, 6)
            self.assertEqual(questions, reversed_questions)
            self.assertNotEqual(identity["sha256"], reversed_identity["sha256"])
            self.assertEqual(identity["qids"], random.Random(42).sample(sorted(row["_id"] for row in rows), 6))
            question = next(row for row in questions if row["qid"] == "c")
            self.assertEqual(question_key(question), ("hotpotqa", "train", "c"))
            self.assertEqual(question["answers"], ["Paris"])
            self.assertEqual(question["gold_titles"], ["First", "Second"])
            self.assertIsNone(next(row for row in questions if row["qid"] == "aa")["gold_titles"])
            source.write_text(json.dumps([*rows, rows[0]]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                sample_train(source, 6)

    def test_perturbations_preserve_prefix_and_content(self):
        hits = fixture_hits(64)
        key = question_key(fixture_question("one"))
        seed, orders = make_orders(hits, key, 42)
        self.assertEqual((seed, orders), make_orders(hits, key, 42))
        self.assertNotEqual(seed, make_orders(hits, key, 43)[0])
        self.assertNotEqual(seed, make_orders(hits, (*key[:2], "two"), 42)[0])
        self.assertEqual(orders[0], hits[:K])
        self.assertEqual(len({tuple(hit["id"] for hit in order) for order in orders}), 4)
        for order in orders:
            self.assertEqual(sorted(order, key=lambda hit: hit["rank"]), hits[:K])
        invalid = fixture_hits()
        invalid[1]["text"] = invalid[0]["text"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            make_orders(invalid, key, 42)
        with self.assertRaisesRegex(ValueError, "expected"):
            make_orders(hits[:7], key, 42)
        prompt = prompt_messages("A question?", orders[2])[-1]["content"]
        self.assertTrue(prompt.startswith(f"Passage 1\nTitle: {orders[2][0]['title']}\n{orders[2][0]['text']}"))
        self.assertNotIn("rank", prompt)
        self.assertNotIn("score", prompt)

    def test_only_unique_nonempty_final_line_contributes(self):
        self.assertEqual(extract_answer("Paris appears in the reasoning\n\nFinal answer: Berlin\n"), "Berlin")
        for text in (
            "Paris", "Final answer: Paris\nMore text", "Final answer:",
            "Final answer: Paris\nFinal answer: Berlin", "final answer: Paris",
        ):
            with self.subTest(text=text):
                self.assertIsNone(extract_answer(text))
        self.assertEqual(score("The city is Paris.", ["Paris", "Lyon"])["acc"], 1)
        self.assertEqual(score("The Paris.", ["paris"]), dict(acc=1, em=1, f1=1.0))
        self.assertEqual(score("not sure", ["no"]), dict(acc=1, em=0, f1=0))
        with self.assertRaisesRegex(ValueError, "empty normalized gold"):
            validate_gold([dict(fixture_question("one"), answers=["the"])])
        with self.assertRaisesRegex(ValueError, "empty normalized gold"):
            score("Paris", ["the"])


class AdapterTests(unittest.TestCase):
    def test_es_preserves_hit_order_and_query(self):
        calls = []

        def request(url, payload, timeout):
            calls.append((url, payload, timeout))
            if payload is None:
                return {"hotpotqa": {"settings": {"index.uuid": "known"}}}
            return {
                "timed_out": False, "_shards": {"failed": 0},
                "hits": {"hits": [
                    {"_id": "es-1", "_score": 4.0, "_source": dict(id="one", title="A", paragraph_text="body A")},
                    {"_id": "es-2", "_score": 4.0, "_source": dict(id="two", title="B", paragraph_text="body B")},
                ]},
            }

        search = Elasticsearch("http://es", "hotpotqa", "known", 5, request)
        search.verify_index()
        hits = search.search("Who?", 2)
        self.assertEqual(calls[1], ("http://es/hotpotqa/_search?allow_partial_search_results=false", {
            "size": 2, "_source": ["id", "title", "paragraph_text"],
            "query": {"match": {"paragraph_text": "Who?"}},
        }, 5))
        self.assertEqual(hits, [
            dict(id="one", backend_id="es-1", title="A", text="body A", score=4.0, rank=1),
            dict(id="two", backend_id="es-2", title="B", text="body B", score=4.0, rank=2),
        ])
        with self.assertRaisesRegex(ServiceError, "UUID"):
            Elasticsearch("http://es", "hotpotqa", "unexpected", 5, request).verify_index()
        with self.assertRaisesRegex(ServiceError, "partial hits"):
            Elasticsearch("http://es", "hotpotqa", "known", 5,
                          lambda *_: {"timed_out": True}).search("Who?", 2)

    def test_reader_sends_exact_token_ids_and_scores_only_final_line(self):
        def request(url, payload, timeout, api_key):
            self.assertEqual(url, "http://reader/v1/completions")
            self.assertEqual(payload["temperature"], 0)
            self.assertEqual(payload["max_tokens"], 256)
            self.assertEqual(payload["prompt"][0], 101)
            self.assertEqual(payload["prompt"][-1], 102)
            return dict(completion(payload), choices=[dict(
                text="The reasoning mentions Paris.\nFinal answer: Berlin", finish_reason="stop",
            )])

        row = reader_with(request).observe(fixture_question("one"), fixture_hits())
        self.assertEqual((row["status"], row["extracted_answer"], row["acc"]), ("ok", "Berlin", 0))
        self.assertEqual(row["input_tokens"], len(row["prompt_token_ids"]))
        self.assertEqual((row["token_check"], row["output_tokens"], row["cached_input_tokens"]), ("match", 5, 2))

    def test_reader_failure_modes_do_not_score(self):
        question, hits = fixture_question("one"), fixture_hits()

        def mismatched(*args):
            result = completion(args[1])
            result["usage"]["prompt_tokens"] += 1
            return result

        def offline(*_):
            raise ServiceError("TimeoutError")

        cases = {
            "token_mismatch": mismatched,
            "truncated": lambda _, payload, *_args: completion(payload, finish="length"),
            "abnormal_finish": lambda _, payload, *_args: completion(payload, finish="content_filter"),
            "format_error": lambda _, payload, *_args: completion(payload, answer=""),
            "api_error": offline,
        }
        for status, request in cases.items():
            with self.subTest(status=status):
                row = reader_with(request).observe(question, hits)
                self.assertEqual(row["status"], status)
                self.assertIsNone(row["acc"])
        row = reader_with(lambda *_: self.fail("overflow must not be sent"), context_limit=256).observe(question, hits)
        self.assertEqual(row["status"], "input_overflow")
        self.assertIsNone(row["input_tokens"])
        self.assertIsNone(row["request_seconds"])
        missing = reader_with(lambda _, payload, *_args: dict(completion(payload), usage=None)).observe(question, hits)
        self.assertEqual((missing["status"], missing["token_check"], missing["output_tokens"]), ("ok", "missing", None))


class RunTests(unittest.TestCase):
    def manifest(self, folder, seed=42):
        config = dict(scope="provisional", perturbation=dict(seed=seed), generation=dict(workers=2),
                      scoring_policy=SCORING_POLICY)
        return dict(run_id=folder.name, config=config, config_id=config_id(config))

    def test_batch_report_and_resume_retry_only_missing_or_api_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "provisional"
            questions = [fixture_question(qid) for qid in ("one", "two", "three")]
            search = FakeSearch(short_question="Question two?")
            calls = Counter()
            failed = True

            def request(_, payload, *_args):
                prompt = bytes(payload["prompt"][1:-1]).decode()
                qid = prompt.rsplit("Question ", 1)[1].removesuffix("?")
                reader = payload["model"]
                key = (reader, tuple(payload["prompt"]))
                calls[key] += 1
                is_original = prompt.startswith("Passage 1\nTitle: Title 0\n") and all(
                    f"Passage {index + 1}\nTitle: Title {index}" in prompt for index in range(K)
                )
                if failed and reader == "14b" and is_original and qid == "one":
                    raise ServiceError("TimeoutError")
                return completion(payload, answer="Berlin" if reader == "14b" and not is_original else "Paris")

            readers = {reader: reader_with(request, reader) for reader in READERS}
            manifest = self.manifest(folder)
            first = run_g0(folder, manifest, questions, search, readers)
            self.assertEqual(first["readers"]["7b"]["valid_observations"], 8)
            self.assertEqual(first["readers"]["14b"]["complete_questions"], 1)
            self.assertEqual(first["readers"]["14b"]["status_counts"]["api_error"], 1)
            self.assertEqual(first["retrieval"]["status_counts"]["invalid_hits"], 1)
            self.assertEqual(first["retrieval"]["attempts"], 3)
            self.assertEqual(sum(calls.values()), 16)

            failed = False
            search.short_question = None
            summary = run_g0(folder, manifest, questions, search, readers, resume=True)
            self.assertEqual(summary["readers"]["7b"]["flip_rate"], 0)
            report = summary["readers"]["14b"]
            self.assertEqual((report["flip_count"], report["complete_questions"], report["flip_rate"]), (3, 3, 1))
            self.assertEqual(report["quality"]["original"]["denominator"], 3)
            self.assertEqual(report["quality"]["perturbed"]["denominator"], 9)
            self.assertEqual(report["request_attempts"], 13)
            self.assertEqual(report["attempt_status_counts"]["api_error"], 1)
            self.assertEqual(summary["scope"], "provisional")
            self.assertEqual(summary["gate_status"], "NOT_EVALUATED")
            self.assertEqual(search.searches, {"Question one?": 1, "Question two?": 2, "Question three?": 1})
            self.assertEqual(sum(calls.values()), 25)
            self.assertEqual(len(calls), 24)

            run_g0(folder, manifest, questions, search, readers, resume=True)
            self.assertEqual(sum(calls.values()), 25)
            self.assertEqual(search.verifications, 2)
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                run_g0(folder, self.manifest(folder, seed=43), questions, search, readers, resume=True)
            with self.assertRaises(FileExistsError):
                run_g0(folder, manifest, questions, search, readers)
            self.assertEqual(sum(calls.values()), 25)
            rows = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
            same_orders = {}
            for row in rows:
                key = (row["qid"], row["order_id"])
                value = (row["paragraph_ids"], row["original_ranks"], row["messages"])
                self.assertEqual(same_orders.setdefault(key, value), value)
            self.assertEqual(len(rows), 24)
            self.assertEqual(len(same_orders), 12)
            self.assertEqual(sum(row["attempt"] == 2 for row in rows), 1)

    def test_p3_includes_format_and_truncation_and_resumes_usage_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "p3"
            questions = [fixture_question("one")]
            search = FakeSearch()
            manifest = self.manifest(folder)
            manifest["config"].update(scoring_policy=P3_SCORING_POLICY, generation=dict(workers=1))
            manifest["config_id"] = config_id(manifest["config"])
            responses = iter((
                lambda payload: completion(payload, answer=""),
                lambda payload: completion(payload, finish="length"),
                lambda payload: dict(completion(payload), usage=None),
                completion,
                completion,
            ))
            reader = reader_with(lambda _, payload, *_args: next(responses)(payload))
            first = run_g0(folder, manifest, questions, search, {"7b": reader})["readers"]["7b"]
            self.assertEqual(first["status_counts"]["missing_usage"], 1)
            self.assertEqual(first["quality"]["all"]["denominator"], 3)
            self.assertEqual(first["complete_questions"], 0)
            report = run_g0(folder, manifest, questions, search, {"7b": reader}, resume=True)["readers"]["7b"]
            self.assertEqual(report["quality"]["all"], dict(denominator=4, correct=2, acc=0.5, em=0.5, f1=0.5))
            self.assertEqual(report["format_error"], dict(count=1, denominator=3, rate=1 / 3))
            self.assertEqual(report["flip_count"], 1)
            self.assertEqual(report["request_attempts"], 5)
            self.assertEqual(report["flip_wilson_95"], wilson_95(1, 1))
            rows = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual([row["status"] for row in rows], ["format_error", "truncated", "ok", "ok"])
            self.assertEqual(rows[0]["raw_response"]["choices"][0]["finish_reason"], "stop")
            self.assertEqual(search.searches, {"Question one?": 1})

    def test_interrupted_run_keeps_already_committed_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "interrupted"
            manifest = self.manifest(folder)
            manifest["config"]["generation"]["workers"] = 1
            manifest["config_id"] = config_id(manifest["config"])
            questions = [fixture_question("one")]
            search = FakeSearch()
            requests = []

            def request(_, payload, *_args):
                if len(requests) == 1:
                    raise RuntimeError("test interruption")
                requests.append(payload)
                return completion(payload)

            readers = {reader: reader_with(request, reader) for reader in READERS}
            with self.assertRaisesRegex(RuntimeError, "test interruption"):
                run_g0(folder, manifest, questions, search, readers)
            first = json.loads((folder / "summary.json").read_text())
            self.assertEqual(first["readers"]["7b"]["valid_observations"], 1)

            recovered = {reader: reader_with(lambda _, payload, *_args: completion(payload), reader)
                         for reader in READERS}
            summary = run_g0(folder, manifest, questions, search, recovered, resume=True)
            self.assertEqual(search.searches["Question one?"], 1)
            self.assertEqual(summary["readers"]["7b"]["request_attempts"], 4)
            self.assertEqual(summary["readers"]["7b"]["complete_questions"], 1)
            self.assertEqual(summary["readers"]["14b"]["complete_questions"], 1)

    def test_run_lock_and_unknown_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "locked"
            manifest = self.manifest(folder)
            with self.assertRaisesRegex(ValueError, "no run database"):
                with open_run(folder, manifest, resume=True):
                    self.fail("no run database")
            with open_run(folder, manifest, resume=False):
                with self.assertRaisesRegex(ValueError, "locked by another process"):
                    with open_run(folder, manifest, resume=True):
                        self.fail("run lock was bypassed")

    def test_cli_rejects_legacy_subset(self):
        self.assertEqual(main(["sample", "--train-file", "train_5000.jsonl"]), 1)

    def test_cli_runs_readers_separately_under_one_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "hotpot_train_v1.1.json"
            source.write_text(json.dumps([dict(
                _id="one", question="Question one?", answer="Paris",
            )]))
            (folder / "tokenizer_config.json").write_text("{}")
            output = folder / "run"
            args = [
                "run", "--train-file", str(source), "--sample-size", "1", "--output", str(output),
                "--es-url", "http://es", "--index-uuid=old-fixture",
            ]
            for reader in READERS:
                args.extend([
                    f"--url-{reader}", f"http://{reader}/v1", f"--release-{reader}", f"fixture-{reader}",
                    f"--tokenizer-{reader}", str(folder),
                ])
            search = FakeSearch()
            requests = []

            def request(_, payload, *_args):
                requests.append(payload)
                return completion(payload)

            def make_reader(config, tokenizer, max_tokens, timeout, api_key):
                return OpenAIReader(config, tokenizer, max_tokens, timeout, api_key, request=request)

            with (
                patch("tokenes_r.g0.Elasticsearch", return_value=search),
                patch("tokenes_r.g0.OpenAIReader", side_effect=make_reader),
                patch("tokenes_r.g0.load_tokenizer", return_value=FakeTokenizer()) as load,
            ):
                self.assertEqual(main([*args, "--only-reader", "7b"]), 0)
                manifest = json.loads((output / "manifest.json").read_text())
                first = json.loads((output / "summary.json").read_text())
                self.assertEqual(first["readers"]["7b"]["valid_observations"], 4)
                self.assertEqual(first["readers"]["14b"]["status_counts"], {"missing": 4})
                self.assertEqual(main([*args, "--resume", "--only-reader", "14b"]), 0)
                self.assertEqual(load.call_count, 2)

            self.assertEqual(json.loads((output / "manifest.json").read_text()), manifest)
            self.assertEqual(search.searches, {"Question one?": 1})
            self.assertEqual(search.verifications, 1)
            self.assertEqual([row["model"] for row in requests],
                             ["Qwen2.5-7B-Instruct"] * 4 + ["Qwen2.5-14B-Instruct"] * 4)
            self.assertEqual([row["prompt"] for row in requests[:4]], [row["prompt"] for row in requests[4:]])
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["readers"]["14b"]["valid_observations"], 4)


if __name__ == "__main__":
    unittest.main()
