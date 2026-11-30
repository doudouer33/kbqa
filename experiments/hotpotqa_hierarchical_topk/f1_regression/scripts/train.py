"""Smoke-test and train the five-output BERT regression head."""

import argparse
import fcntl
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import transformers

from common import (
    CHECKPOINT_RULE, CLASSES, atomic_json, checkpoint, dataset_splits, freeze_json, paths,
    provenance, read_json, regression_metrics, require, select_epsilon, sources,
)
from model import (
    INITIAL_LOSS_SCALE, batches, dataset_for, make_optimizer, new_model, prediction_rows,
    run_epoch, seed_everything, tokenizer_for,
)
from training_common import setup_device, write_jsonl


def smoke(spec, rows, actual, tokenizer, device):
    zero = np.flatnonzero((actual == 0).all(axis=1))[0]
    fractional = np.flatnonzero(((actual > 0) & (actual < 1)).any(axis=1))[0]
    indices = [zero, fractional, *[i for i in range(8) if i not in (zero, fractional)]][:8]
    data = dataset_for([rows[i] for i in indices], tokenizer, spec.config["max_sequence_length"], actual[indices])
    require(data.tensors[-1].shape == (8, 5) and torch.all(data.tensors[-1][0] == 0)
            and torch.any((data.tensors[-1][1] > 0) & (data.tensors[-1][1] < 1)), "Smoke target check failed")
    seed_everything(spec.config["seed"])
    model = new_model(spec, device)
    probe = model.bert.encoder.layer[0].attention.self.query.weight.detach().clone()
    optimizer, scheduler, scaler = make_optimizer(model, spec, 1)
    train_loss, _ = run_epoch(model, batches(data, 8), device, optimizer, scaler, scheduler, spec.config["gradient_clip"])
    require(bool((probe != model.bert.encoder.layer[0].attention.self.query.weight).any()), "Smoke encoder did not update")
    val_loss, pred = run_epoch(model, batches(data, 8), device)
    require(pred.shape == (8, 5) and ((0 <= pred) & (pred <= 1)).all(), "Smoke output check failed")
    reconstructed = -np.mean(actual[indices] * np.log(pred) + (1 - actual[indices]) * np.log1p(-pred))
    require(abs(reconstructed - val_loss) < 1e-6, "Smoke BCE and sigmoid consistency check failed")
    example = np.array([[.4, .625, .5, .625, .75], [.625, .625, .625, .625, .625]])
    require(select_epsilon(example, 0).tolist() == [10, 0]
            and select_epsilon(example, .125).tolist() == [1, 0]
            and select_epsilon(example, .375).tolist() == [0, 0], "Smoke epsilon decision failed")
    atomic_json(spec.training / "smoke.json", {
        "status": "passed", "sample_count": 8, "output_shape": list(pred.shape), "train_bce": train_loss,
        "validation_bce_on_smoke_sample": val_loss, "continuous_targets_verified": True, "zero_targets_verified": True,
        "encoder_updated": True, "epsilon_rule_verified": True,
    })
    print("SMOKE PASS: 8 questions, five continuous targets, BCE, encoder update and epsilon rules", flush=True)


def train(spec, datasets, tokenizer, device, plan):
    cfg = spec.config
    size = cfg["train_batch_size"]
    train_rows, train_cohort = datasets["train"]
    val_rows, val_cohort = datasets["val"]
    train_f1, val_f1 = train_cohort.f1[:, CLASSES], val_cohort.f1[:, CLASSES]
    train_data = dataset_for(train_rows, tokenizer, cfg["max_sequence_length"], train_f1)
    val_loader = batches(dataset_for(val_rows, tokenizer, cfg["max_sequence_length"], val_f1), size)
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        saved = checkpoint(spec.training, epoch)
        if saved.is_dir():
            require(len(history) == epoch - 1, "Checkpoint sequence has a gap")
            record = read_json(saved / "epoch.json")
            require(record["epoch"] == epoch, "Checkpoint epoch mismatch")
            history.append(record)
    if len(history) < cfg["epochs"]:
        seed_everything(cfg["seed"])
        last = checkpoint(spec.training, len(history)) if history else None
        model = new_model(spec, device, last)
        optimizer, scheduler, scaler = make_optimizer(model, spec, math.ceil(len(train_rows) / size) * cfg["epochs"])
        if last:
            state = torch.load(last / "resume.pt", map_location="cpu")
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            del state
        for epoch in range(len(history) + 1, cfg["epochs"] + 1):
            start = time.monotonic()
            seed = cfg["seed"] + epoch - 1
            seed_everything(seed)
            train_loss, _ = run_epoch(model, batches(train_data, size, seed), device, optimizer, scaler, scheduler,
                                      cfg["gradient_clip"])
            val_loss, predicted = run_epoch(model, val_loader, device)
            record = {"epoch": epoch, "train_bce": train_loss, "validation_bce": val_loss,
                      "validation_regression": regression_metrics(val_f1, predicted),
                      "learning_rate_end": scheduler.get_last_lr()[0], "seconds": round(time.monotonic() - start, 3)}
            saved = checkpoint(spec.training, epoch)
            saved.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=saved.parent, suffix=".tmp") as temporary:
                staged = Path(temporary) / "epoch"
                model.save_pretrained(staged)
                atomic_json(staged / "epoch.json", record)
                write_jsonl(staged / "validation_f1.jsonl", prediction_rows(val_rows, predicted))
                if epoch < cfg["epochs"]:
                    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                "scaler": scaler.state_dict()}, staged / "resume.pt")
                staged.replace(saved)
            (checkpoint(spec.training, epoch - 1) / "resume.pt").unlink(missing_ok=True)
            history.append(record)
            atomic_json(spec.training / "history.json", {"plan": plan, "history": history})
            print(f"Epoch {epoch}/{cfg['epochs']} train BCE={train_loss:.6f} val BCE={val_loss:.6f} "
                  f"seconds={record['seconds']:.1f}", flush=True)
    atomic_json(spec.training / "history.json", {"plan": plan, "history": history})
    best = min(history, key=lambda entry: (entry["validation_bce"], entry["epoch"]))
    saved = checkpoint(spec.training, best["epoch"])
    freeze_json(spec.training / "frozen_checkpoint.json", {
        "selection_split": "val", "selection_rule": CHECKPOINT_RULE, "configuration": cfg, "sources": plan["sources"],
        "epoch": best["epoch"], "validation_bce": best["validation_bce"],
        "weights": provenance(saved / "pytorch_model.bin"), "model_config": provenance(saved / "config.json"),
        "validation_cache": provenance(saved / "validation_f1.jsonl"),
    })
    print(f"Frozen checkpoint: epoch {best['epoch']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run only the eight-question GPU smoke test")
    args = parser.parse_args()
    spec = paths()
    spec.training.mkdir(parents=True, exist_ok=True)
    with (spec.training / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = setup_device(spec)
        datasets = dataset_splits(spec, ("train", "val"))
        rows, cohort = datasets["train"]
        actual = cohort.f1[:, CLASSES]
        plan = {"configuration": spec.config, "sources": sources(spec), "input": ["question"], "output_k": list(CLASSES),
                "loss": "BCEWithLogitsLoss over continuous Answer F1", "optimizer": "AdamW",
                "scheduler": "linear decay with 0.1 warmup ratio (37 of 375 steps)",
                "gradient_accumulation": 1, "padding": "dynamic to multiple of 8",
                "initial_loss_scale": INITIAL_LOSS_SCALE, "checkpoint_selection": CHECKPOINT_RULE,
                "train_questions": len(rows), "train_zero_target_vectors": int((actual == 0).all(axis=1).sum()),
                "validation_questions": len(datasets["val"][0]),
                "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__, "cuda": torch.version.cuda,
                "transformers": transformers.__version__}
        freeze_json(spec.training / "plan.json", plan)
        tokenizer = tokenizer_for(spec)
        report = spec.training / "smoke.json"
        if args.smoke or not report.exists():
            smoke(spec, rows, actual, tokenizer, device)
        require(read_json(report)["status"] == "passed", "Smoke test must pass before formal training")
        if not args.smoke:
            train(spec, datasets, tokenizer, device, plan)


if __name__ == "__main__":
    main()
