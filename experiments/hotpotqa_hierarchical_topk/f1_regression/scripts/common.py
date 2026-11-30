"""Frozen data, model selection, and Question Only inference shared by the entry points."""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parents[1]
PARENT = HERE.parent
sys.path.append(str(PARENT / "scripts"))

from prepare_data import provenance, read_json, read_rows, require
from training_common import CLASSES, checkpoint, load_data
from analysis.hotpot_formal_runner.storage import atomic_json

KS = np.array(CLASSES)
DIRS = {"val": "validation", "test": "test"}
SIZES = {"train": 4000, "val": 500, "test": 500}
TRAINING_FIELDS = (
    "model", "revision", "seed", "device", "mixed_precision", "learning_rate", "train_batch_size",
    "max_sequence_length", "weight_decay", "warmup_ratio", "gradient_clip", "score_lambda",
)
CHECKPOINT_RULE = ["validation BCE ascending", "epoch ascending"]
POLICY_RULE = ["score descending", "mean F1 descending", "mean context tokens ascending"]


@dataclass(frozen=True)
class Paths:
    config: dict
    settings: dict
    selection: dict
    metrics: Path
    validation_report: Path
    split_manifest: Path
    label_config_path: Path
    training_config_path: Path
    settings_path: Path
    training: Path

    def output(self, split):
        return self.training.parent / DIRS[split]


def paths():
    parent_cfg = PARENT / "configs/training_settings.json"
    label_cfg = PARENT / "configs/label_settings.json"
    settings_path = HERE / "configs/regression_settings.json"
    settings = read_json(settings_path)
    training = read_json(parent_cfg)
    selection = read_json(label_cfg)["selection"]
    require(settings == {"epochs": 3, "candidate_ks": list(CLASSES), "epsilon_hundredths": [0, 30],
                         "shuffle_repeats": 1000, "shuffle_seed": 42}, "Unexpected regression protocol settings")
    config = {field: training[field] for field in TRAINING_FIELDS}
    config["epochs"] = settings["epochs"]
    require(config["score_lambda"] == 0.1 and selection["token_scale"] == 1000, "Unexpected score definition")
    data = PARENT / "data"
    return Paths(config, settings, selection, data / "per_question_metrics.jsonl",
                 PARENT / "runs/analysis/validation_report.json", data / "splits/split_manifest.json",
                 label_cfg, parent_cfg, settings_path, HERE / "runs/training")


def sources(spec):
    return {name: provenance(getattr(spec, name)) for name in
            ("metrics", "validation_report", "split_manifest", "label_config_path", "training_config_path", "settings_path")}


def dataset_splits(spec, splits):
    manifest = read_json(spec.split_manifest)
    require(manifest["configuration"]["sizes"] == SIZES, "Unexpected frozen split sizes")
    result, _ = load_data(spec, splits)
    for split in splits:
        rows, cohort = result[split]
        path = spec.split_manifest.parent / f"{split}.jsonl"
        qids = list(read_rows(path, manifest["splits"][split]["qid_jsonl_sha256"]))
        require(qids == [{"qid": row["qid"]} for row in rows], f"Frozen {split} QID file is misaligned")
        require(np.isin(cohort.types, ["bridge", "comparison"]).all(), f"Unexpected {split} question types")
    return result


def select_epsilon(predicted, epsilon):
    return KS[np.argmax(predicted >= predicted.max(axis=1, keepdims=True) - epsilon, axis=1)]


def correlation(actual, predicted):
    if len(actual) < 2:
        return {"pearson": None, "spearman": None, "reason": "Fewer than two questions"}
    constant = [name for name, values in (("true", actual), ("predicted", predicted)) if np.ptp(values) == 0]
    if constant:
        return {"pearson": None, "spearman": None, "reason": "Constant " + " and ".join(constant) + " vector"}
    return {"pearson": float(np.corrcoef(actual, predicted)[0, 1]),
            "spearman": float(np.corrcoef(rankdata(actual), rankdata(predicted))[0, 1]), "reason": None}


def regression_metrics(actual, predicted):
    require(actual.shape == predicted.shape and actual.shape[1] == KS.size, "Misaligned regression arrays")
    error = predicted - actual
    true_std, pred_std = actual.std(axis=0), predicted.std(axis=0)
    gain_true, gain_pred = actual[:, 1:] - actual[:, :1], predicted[:, 1:] - predicted[:, :1]
    return {
        "count": len(actual),
        "std_ddof": 0,
        "overall": {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean()))},
        "per_k": {
            str(k): {"mae": float(np.abs(error[:, j]).mean()), "rmse": float(np.sqrt(np.square(error[:, j]).mean())),
                     "true_mean": float(actual[:, j].mean()), "predicted_mean": float(predicted[:, j].mean()),
                     "true_std": float(true_std[j]), "predicted_std": float(pred_std[j]),
                     "predicted_to_true_std_ratio": float(pred_std[j] / true_std[j]) if true_std[j] else None,
                     **correlation(actual[:, j], predicted[:, j])}
            for j, k in enumerate(CLASSES)
        },
        "gain_vs_k0": {
            str(k): {"true_mean": float(gain_true[:, j].mean()), "predicted_mean": float(gain_pred[:, j].mean()),
                     "true_std": float(gain_true[:, j].std()), "predicted_std": float(gain_pred[:, j].std()),
                     **correlation(gain_true[:, j], gain_pred[:, j])}
            for j, k in enumerate(CLASSES[1:])
        },
        "curve_variability": {
            "true_within_question_range_quantiles": np.quantile(np.ptp(actual, axis=1), [0, .25, .5, .75, 1]).tolist(),
            "predicted_within_question_range_quantiles": np.quantile(np.ptp(predicted, axis=1), [0, .25, .5, .75, 1]).tolist(),
            "predicted_unique_curves": int(np.unique(predicted, axis=0).shape[0]),
            "fraction_predicted_gain_positive": (gain_pred > 0).mean(axis=0).tolist(),
            "gain_k_order": list(CLASSES[1:]),
        },
    }


def freeze_json(path, value):
    if path.exists():
        require(read_json(path) == value, f"Frozen artifact differs: {path}")
    else:
        atomic_json(path, value)


def frozen_checkpoint(spec):
    path = spec.training / "frozen_checkpoint.json"
    frozen = read_json(path)
    require(frozen["configuration"] == spec.config and frozen["sources"] == sources(spec)
            and frozen["selection_split"] == "val" and frozen["selection_rule"] == CHECKPOINT_RULE,
            "Frozen checkpoint configuration or data changed")
    directory = checkpoint(spec.training, frozen["epoch"])
    require(frozen["model_config"] == provenance(directory / "config.json")
            and frozen["weights"] == provenance(directory / "pytorch_model.bin")
            and frozen["validation_cache"] == provenance(directory / "validation_f1.jsonl"),
            "Frozen checkpoint or its Validation predictions changed")
    return frozen, directory


def prediction_array(rows, qids):
    require([r["qid"] for r in rows] == qids, "Prediction QID order or coverage differs")
    pred = np.array([r["predicted_f1"] for r in rows], dtype=float)
    require(pred.shape == (len(qids), KS.size) and np.all((0 <= pred) & (pred <= 1)),
            "Invalid predicted F1 vectors")
    return pred
