"""Five independent BERT logits and soft-target BCE training."""

import math

import torch
from torch.utils.data import TensorDataset

from common import CLASSES, require
from experiments.hotpotqa_hierarchical_topk.scripts.train import (
    INITIAL_LOSS_SCALE, batches, make_optimizer, seed_everything, tokenizer_for,
)


def dataset_for(rows, tokenizer, max_length, targets=None):
    encoded = tokenizer([row["question"] for row in rows], padding=True, pad_to_multiple_of=8,
                        truncation=True, max_length=max_length, return_tensors="pt")
    fields = (encoded[key] for key in ("input_ids", "attention_mask", "token_type_ids"))
    if targets is None:
        targets = torch.empty((len(rows), 0), dtype=torch.float32)
    else:
        targets = torch.as_tensor(targets, dtype=torch.float32)
        require(targets.shape == (len(rows), len(CLASSES)) and bool(((0 <= targets) & (targets <= 1)).all()),
                "Invalid continuous F1 supervision")
    return TensorDataset(*fields, targets)


def new_model(spec, device, directory=None):
    from transformers import BertForSequenceClassification

    labels = {i: str(k) for i, k in enumerate(CLASSES)}
    kwargs = {"local_files_only": True}
    if directory is None:
        kwargs.update(revision=spec.config["revision"], num_labels=len(labels), id2label=labels,
                      label2id={name: i for i, name in labels.items()})
    model = BertForSequenceClassification.from_pretrained(str(directory) if directory else spec.config["model"], **kwargs)
    require(model.config.id2label == labels, "Output order does not match the five candidate k values")
    return model.to(device)


def run_epoch(model, loader, device, optimizer=None, scaler=None, scheduler=None, clip=1.0):
    training = optimizer is not None
    model.train(training)
    criterion = torch.nn.BCEWithLogitsLoss(reduction="sum")
    numerator = denominator = 0
    predictions = []
    with torch.set_grad_enabled(training):
        for ids, mask, segments, target in loader:
            ids, mask, segments, target = (x.to(device, non_blocking=True) for x in (ids, mask, segments, target))
            with torch.cuda.amp.autocast(dtype=torch.float16):
                logits = model(input_ids=ids, attention_mask=mask, token_type_ids=segments).logits
            require(logits.shape == (len(ids), len(CLASSES)), "Unexpected model output shape")
            if target.numel():
                loss_sum = criterion(logits.float(), target)
                numerator = numerator + loss_sum.detach()
                denominator += target.numel()
                if training:
                    loss = loss_sum / target.numel()
                    require(torch.isfinite(loss).item(), "Nonfinite BCE training loss")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= previous_scale:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            if not training:
                predictions.append(logits.detach().float().sigmoid())
    loss = float(numerator) / denominator if denominator else None
    require(loss is None or math.isfinite(loss), "Nonfinite epoch BCE loss")
    return loss, torch.cat(predictions).cpu().numpy() if predictions else None


def prediction_rows(rows, predicted):
    return ({"qid": row["qid"], "predicted_f1": vector.tolist()} for row, vector in zip(rows, predicted))
