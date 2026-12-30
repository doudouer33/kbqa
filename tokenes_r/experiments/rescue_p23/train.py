"""Inner early stopping on original training questions, then full eligible refit."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from multiprocessing import get_context
from time import perf_counter

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.nn import functional as F

from ..task2_rescue.common import require, savez
from .common import (METHODS, N, SEEDS, SLOTS, T, Stage, cpu, fold_indices,
                     load_a, paths, validated)
from .model import AUX, Rescue, learn, losses, pair_fraction, tensors


def torch_cpu():
    cpu()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def split(data, seed, f):
    full, test = fold_indices(data["fold"], f)
    train = full[data["closed"][full] == 0]
    original = train[train < N]
    strata = [f'{d}:{z}' for d, z in zip(data["keys"][original, 0], data["z"][original])]
    _, val = train_test_split(original, test_size=T["inner"], stratify=strata,
                              random_state=seed*100+f)
    fit = np.setdiff1d(train, val)
    require(len(train) == 1285-(data["closed"][test] == 0).sum()
            and (fit >= N).sum() == 614 and (val < N).all()
            and (data["z"][train] >= 0).all(), "P2 eligibility")
    return train, test, fit, np.sort(val)


def optimize(data, method, ix, seed, *, val=None, epochs=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = learn(data, ix, method)
    x = tensors(data, ix, params, method, auxiliary=True)
    z = torch.tensor(data["z"][ix], dtype=torch.float32)
    y = None
    fraction = 0.
    if method in AUX:
        y = torch.tensor(data["ya"][ix], dtype=torch.float32)
        require(torch.all((y >= 0).sum(-1) == torch.from_numpy(SLOTS)).item(), "A observations")
        fraction = pair_fraction(y)
    model = Rescue(x["x"].shape[1])
    optim = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    if val is not None:
        xv = tensors(data, val, params, method)
        zv = torch.tensor(data["z"][val], dtype=torch.float32)
    history, best_loss, chosen = [], np.inf, 0
    for epoch in range(1, (epochs or T["max_epochs"])+1):
        model.train()
        sequence = rng.permutation(len(ix))
        running = np.zeros(6)
        for start in range(0, len(ix), T["batch"]):
            ids = torch.from_numpy(sequence[start:start+T["batch"]])
            optim.zero_grad(set_to_none=True)
            pred = model(**{key: value[ids] for key, value in x.items()})
            cost = losses(method, pred, z[ids], y[ids] if y is not None else None, fraction)
            cost[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"], error_if_nonfinite=True)
            optim.step()
            running += len(ids)*cost.detach().numpy()
        history.append(list(running/len(ix)))
        if val is not None:
            model.eval()
            with torch.inference_mode():
                loss = F.binary_cross_entropy_with_logits(model(**xv)[0], zv).item()
            history[-1].append(loss)
            if loss < best_loss:
                best_loss, chosen = loss, epoch
            if epoch-chosen >= T["patience"]:
                break
    require(np.isfinite(history).all() and (val is None or chosen > 0), "optimization failure")
    return model.eval(), params, np.array(history), chosen, fraction


def fit_one(data, method, seed, f, *, smoke=False):
    train, test, fit, val = split(data, seed, f)
    rng_seed = seed*100+f
    start = perf_counter()
    if smoke:
        # Same outer split as the full fit, only a training subset and no outer prediction.
        train, test = fit[:128], val[:32]
        fit, val = train[:96], train[96:]
    _, inner, curve, chosen, _ = optimize(data, method, fit, rng_seed, val=val,
                                          epochs=2 if smoke else None)
    t1 = perf_counter()
    model, final, history, _, fraction = optimize(data, method, train, rng_seed, epochs=chosen)
    t2 = perf_counter()
    # Generate r for every held-out question without knowing eligibility.
    with torch.inference_mode():
        inputs = tensors(data, test, final, method)
        p = model(**inputs)[0].sigmoid().numpy()
    end = perf_counter()
    require(np.isfinite(p).all() and len(p) == len(test), "missing predictions")
    arrays = dict(train=train, test=test, fit=fit, val=val, r=p, inner_curve=curve,
                  curve=history, chosen=chosen, fraction=fraction,
                  **{"inner_"+k: a for k, a in inner.items()}, **final,
                  **{"net_"+k: v.numpy() for k, v in model.state_dict().items()})
    times = dict(select_s=t1-start, refit_s=t2-t1, predict_s=end-t2)
    return arrays, times


def restore(arrays):
    state = {k[4:]: torch.from_numpy(v) for k, v in arrays.items() if k.startswith("net_")}
    model = Rescue(state["shared.0.weight"].shape[1])
    model.load_state_dict(state)
    return model.eval()


def worker(job):
    root, seed, f, deps, smoke = job
    torch_cpu()
    data = load_a(root)
    prefix = "smoke" if smoke else f"fits/{seed}"
    for method in METHODS:
        name = f"{prefix}/{f}/{method}"
        stage = Stage(root, name, ["train", "model"], dict(**deps, seed=seed, fold=f, method=method,
                                                           smoke=smoke))
        if stage.cached:
            continue
        arrays, times = fit_one(data, method, seed, f, smoke=smoke)
        path = root/name/"fit.npz"
        savez(path, **arrays)
        stage.finish([path], **times, chosen=int(arrays["chosen"]), n=len(arrays["train"]),
                     n_orders=23*len(arrays["train"]) if method in AUX else 0,
                     rank_fraction=arrays["fraction"])
        print("fitted", seed, f, method, "epochs", arrays["chosen"], flush=True)


def train(root, seeds, workers, smoke):
    deps = dict(inputs=validated(root, "input"))
    if not smoke:
        for method in METHODS:
            deps[method] = validated(root, f"smoke/0/{method}")
    jobs = [(root, seed, f, deps, smoke) for seed in seeds for f in range(1 if smoke else 5)]
    if workers == 1:
        for job in jobs:
            worker(job)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            list(pool.map(worker, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("part", choices=["smoke", "first", "rest", "all"])
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    seeds = {"smoke": SEEDS[:1], "first": SEEDS[:1], "rest": SEEDS[1:], "all": SEEDS}[args.part]
    train(paths(args.run)[0], seeds, 1 if args.part == "smoke" else args.workers, args.part == "smoke")
