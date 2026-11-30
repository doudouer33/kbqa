"""Bind saved predictions and require a frozen Validation policy before Test."""

from common import (
    CHECKPOINT_RULE, CLASSES, HERE, POLICY_RULE, frozen_checkpoint, prediction_array,
    provenance, read_json, read_rows, require,
)


def epsilon_grid(spec):
    first, last = spec.settings["epsilon_hundredths"]
    return [index / 100 for index in range(first, last + 1)]


def evaluation_protocol(spec):
    return {
        "version": 1,
        "checkpoint": provenance(spec.training / "frozen_checkpoint.json"),
        "checkpoint_selection": CHECKPOINT_RULE,
        "population": "all questions in each frozen split",
        "model_input": ["question"],
        "candidate_ks": list(CLASSES),
        "epsilon_validation_grid": epsilon_grid(spec),
        "epsilon_decision": "smallest k with predicted F1 >= max predicted F1 - epsilon",
        "epsilon_selection": [*POLICY_RULE, "epsilon ascending"],
        "type_rule_selection": [*POLICY_RULE, "k_bridge ascending", "k_comparison ascending"],
        "type_rule_input": "dataset-provided type metadata",
        "score_lambda": spec.config["score_lambda"],
        "token_scale": spec.selection["token_scale"],
        "oracle": {"objective": "maximum actual Answer F1", "tie_atol": spec.selection["tie_atol"],
                   "tie_break": ["context tokens ascending", "k ascending"]},
        "matched_cost": "split-specific linear interpolation on adjacent fixed k and on their upper convex hull; null outside",
        "shuffle": {"repeats": spec.settings["shuffle_repeats"], "seed": spec.settings["shuffle_seed"],
                    "rng": "NumPy Generator(PCG64), freshly seeded for each split",
                    "unit": "permutation of the model's selected k across frozen QID order",
                    "std_ddof": 1, "interval": "empirical [2.5%, 97.5%] quantiles, linear interpolation",
                    "score_percentile": "midrank empirical percentile",
                    "score_upper_tail": "(1 + count(shuffled score >= actual score)) / (1 + repeats)"},
        "evidence": "Sentence Evidence Recall Lower Bound for offline analysis only",
        "code": {file.name: provenance(file) for file in sorted((HERE / "scripts").glob("*.py"))},
    }


def selected_policy(spec):
    path = spec.output("val") / "selected_policy.json"
    policy = read_json(path)
    require(policy["selection_split"] == "val" and policy["protocol"] == evaluation_protocol(spec),
            "The frozen Validation evaluation protocol differs")
    require(policy["epsilon"] in epsilon_grid(spec)
            and set(policy["type_rule"]) == {"k_bridge", "k_comparison"}
            and all(k in CLASSES for k in policy["type_rule"].values()), "Invalid frozen policy")
    require(policy["validation_prediction_manifest"] == provenance(spec.output("val") / "prediction_manifest.json"),
            "Frozen Validation prediction manifest differs")
    return policy


def prediction_manifest(spec, split):
    output = spec.output(split)
    result = {
        "split": split, "candidate_ks": list(CLASSES),
        "checkpoint": provenance(spec.training / "frozen_checkpoint.json"),
        "predictions": provenance(output / "predicted_f1.jsonl"),
    }
    if split == "test":
        selected_policy(spec)
        result["selected_policy"] = provenance(spec.output("val") / "selected_policy.json")
    return result


def load_predictions(spec, split, rows):
    frozen_checkpoint(spec)
    expected = prediction_manifest(spec, split)
    output = spec.output(split)
    require(read_json(output / "prediction_manifest.json") == expected, f"Frozen {split} predictions differ")
    predictions = list(read_rows(output / "predicted_f1.jsonl", expected["predictions"]["sha256"]))
    return prediction_array(predictions, [row["qid"] for row in rows])
