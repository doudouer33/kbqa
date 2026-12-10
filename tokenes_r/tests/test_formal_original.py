import tempfile
import unittest
from pathlib import Path

from tokenes_r.adapters import OpenAIReader
from tokenes_r.evaluate import p3_score_observation
from tokenes_r.g1_retrieval import KS
from tokenes_r.ops.formal_original import compare_probes, generate, parallel_observe
from tokenes_r.ops.formal_original_report import audit_probe, group_metrics, report
from tokenes_r.ops.prompt_compare_v6 import V6Tokenizer
from tokenes_r.storage import config_id, export_json, open_run


class FixedTokenizer:
    def apply_chat_template(self, messages, **options):
        return {"input_ids": [42, 84]}


class FormalOriginalTests(unittest.TestCase):
    def test_parallel_results_keep_their_input_keys(self):
        items = [(i, chr(65 + i)) for i in range(12)]
        for workers in (1, 2, 4):
            self.assertEqual(dict(parallel_observe(items, str.lower, workers)),
                             {key: value.lower() for key, value in items})
        self.assertEqual(list(parallel_observe([], str.lower, 4)), [])

    def test_probe_runs_all_candidates_and_exports_auditable_selection(self):
        items = {(dataset, "train", "42", "14b", k, 0): None
                 for dataset in ("frames", "hotpotqa", "musique", "nq", "triviaqa")
                 for k in (0, 1, 2, 4, 8, 16, 32, 64)}
        row = dict(status="ok", acc=1, em=1, f1=1., input_tokens=1, output_tokens=8, prompt_token_ids=[3],
                   prediction="Final answer: Blue", extracted_answer="Blue", finish_reason="stop", request_seconds=1)
        fields = dict(run_id="synthetic", config_id="test")
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)
            probe = compare_probes(items, lambda _: row, output, fields)
            self.assertEqual([r["workers"] for r in probe["rounds"]], [1, 1, 2, 4])
            self.assertTrue(all(not r["mismatches"] for r in probe["rounds"]))
            self.assertEqual(audit_probe(output, items, fields)["selected_workers"], probe["selected_workers"])

    def test_resume_reuses_historical_and_terminal_keys_and_retries_errors(self):
        keys = [("frames", "dev", "42", "14b", k, 0) for k in (0, 1, 2)]
        items = {key: (None, None, {"k": key[-2]}) for key in keys}
        config = dict(experiment="test-formal-v6")
        manifest = dict(config=config, config_id=config_id(config))
        called = []

        def observe(item):
            k = item[2]["k"]
            called.append(k)
            if k == 1 and called.count(1) == 1:
                return dict(status="api_error", acc=None)
            return dict(status="truncated", acc=0)

        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "run"
            with open_run(output, manifest, False) as (journal, _):
                journal.append("prediction", keys[0], dict(status="ok", acc=1, observation_source="historical"))
                self.assertFalse(generate(journal, items, observe, {}, 2))
                self.assertCountEqual(called, [1, 2])
            with open_run(output, manifest, True) as (journal, _):
                self.assertTrue(generate(journal, items, observe, {}, 2))
                self.assertTrue(generate(journal, items, observe, {}, 2))
                self.assertCountEqual(called, [1, 1, 2])
                self.assertEqual([journal.latest("prediction")[k]["attempt"] for k in keys], [1, 2, 1])

    def test_group_denominators_keep_failures_out_of_quality(self):
        common = dict(observation_source="new", request_seconds=0.5, input_tokens=123, output_tokens=20)
        rows = [dict(common, status="ok", acc=0, em=0, f1=0., extracted_answer="I don't know"),
                dict(common, status="truncated", acc=0, em=0, f1=0., extracted_answer=None),
                dict(common, status="api_error", acc=None)]
        group = group_metrics(rows, expected=4)
        self.assertEqual(group["scored"], 2)
        self.assertEqual(group["missing"], 1)
        self.assertEqual(group["refusal_rate"], 1)
        self.assertEqual(group["truncation_rate"], 0.5)
        self.assertEqual(group["input_tokens"], 246)

    def test_audited_run_exports_complete_predictions_and_tables(self):
        questions = [dict(dataset=dataset, split="dev" if dataset == "frames" else "train", qid="42",
                          question="What color?", answers=["blue"])
                     for dataset in ("frames", "hotpotqa", "musique", "nq", "triviaqa")]
        items = {}
        for q in questions:
            prefix = {key: q[key] for key in ("dataset", "split", "qid")}
            for k in KS:
                key = (q["dataset"], q["split"], q["qid"], "14b", k, 0)
                items[key] = q, [], dict(prefix, k=k, order_id=0, order_seed=None, paragraph_ids=[], original_ranks=[])
        settings = dict(model="reader", url="http://localhost/v1", context_limit=32768)
        config = dict(generation=dict(readers={"14b": settings}, decode=dict(max_tokens=256)))
        fields = dict(run_id="synthetic", config_id=config_id(config))
        manifest = dict(config=config, **fields)
        tokenizer = V6Tokenizer(FixedTokenizer())

        def request(url, payload, timeout, api_key):
            return dict(model="reader", usage=dict(prompt_tokens=2, completion_tokens=5),
                        choices=[dict(text="Reasoning: It is blue.\nFinal answer: blue", finish_reason="stop")])

        client = OpenAIReader(settings, tokenizer, 256, 90, request=request)

        def observe(item):
            return p3_score_observation(client.observe(*item[:2]))

        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "run"
            with open_run(output, manifest, False) as (journal, _):
                export_json(output / "manifest.json", manifest)
                export_json(output / "questions.jsonl", questions, lines=True)
                export_json(output / "retrieval.jsonl", [], lines=True)
                export_json(output / "contexts.jsonl", [item[2] for item in items.values()], lines=True)
                probe = compare_probes(items, observe, output, fields)
                self.assertTrue(generate(journal, items, observe, fields, probe["selected_workers"]))
                self.assertTrue(report(output, journal, manifest, questions, [], items, {}, tokenizer))
                self.assertEqual(len((output / "quality_cost.csv").read_text().splitlines()), 49)
                self.assertEqual(len((output / "predictions.jsonl").read_text().splitlines()), 40)


if __name__ == "__main__":
    unittest.main()
