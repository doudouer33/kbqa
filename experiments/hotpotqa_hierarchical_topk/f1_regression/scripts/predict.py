"""Export five predicted Answer F1 values per QID from the frozen checkpoint."""

import argparse

from common import DIRS, atomic_json, dataset_splits, frozen_checkpoint, paths, prediction_array, read_rows
from protocol import prediction_manifest, selected_policy
from training_common import setup_device, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(DIRS), required=True)
    split = parser.parse_args().split
    spec = paths()
    if split == "test":
        selected_policy(spec)
    frozen, directory = frozen_checkpoint(spec)
    rows, _ = dataset_splits(spec, (split,))[split]
    if split == "val":
        result = list(read_rows(directory / "validation_f1.jsonl", frozen["validation_cache"]["sha256"]))
    else:
        from model import batches, dataset_for, new_model, prediction_rows, run_epoch, tokenizer_for

        device = setup_device(spec)
        dataset = dataset_for(rows, tokenizer_for(spec), spec.config["max_sequence_length"])
        model = new_model(spec, device, directory)
        _, predicted = run_epoch(model, batches(dataset, spec.config["train_batch_size"]), device)
        result = list(prediction_rows(rows, predicted))
    prediction_array(result, [row["qid"] for row in rows])
    output = spec.output(split)
    write_jsonl(output / "predicted_f1.jsonl", result)
    atomic_json(output / "prediction_manifest.json", prediction_manifest(spec, split))
    print(f"Saved {len(result)} predictions for {split} from epoch {frozen['epoch']}", flush=True)


if __name__ == "__main__":
    main()
