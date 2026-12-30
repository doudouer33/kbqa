"""Lock unconditional r outputs, then obtain order diagnostics from frozen models."""
import sys

import numpy as np
import torch

from ..task2_rescue.common import require, savez, sealed, table
from .common import (METHODS, N, SEEDS, SLOTS, Stage, load_a, paths, read_npz,
                     validated)
from .model import AUX, ORDER, tensors
from .train import restore, torch_cpu


def dependencies(root, seed):
    return {f"{m}.{f}": validated(root, f"fits/{seed}/{f}/{m}") for m in METHODS for f in range(5)}


def collate(root, seed):
    torch_cpu()
    deps = dependencies(root, seed)
    deps["input"] = validated(root, "input")
    stage = Stage(root, f"oof/{seed}", ["collate", "model", "train"], deps)
    if stage.cached:
        return
    data = load_a(root)
    out = root/"oof"/str(seed)
    # Only the probabilities produced by the original feature path feed P3.
    r = {m: np.full(N, np.nan) for m in METHODS}
    fold_info, curves = [], []
    for m in METHODS:
        for f in range(5):
            source = root/f"fits/{seed}/{f}/{m}"
            a = read_npz(source/"fit.npz")
            info = sealed(source/"complete.json")
            tr, test = a["train"], a["test"]
            require(np.array_equal(test, np.flatnonzero(data["fold"] == f))
                    and np.array_equal(tr, np.flatnonzero((data["fold"] != f) & (data["z"] >= 0)))
                    and np.isnan(r[m][test]).all(), "OOF partition")
            r[m][test] = a["r"]
            val, fit = a["val"], a["fit"]
            n_pair = ((data["ya"][tr] == 1).any(2) & (data["ya"][tr] == 0).any(2))
            fold_info.append(dict(seed=seed, method=m, fold=f, n=len(tr), positives=int(data["z"][tr].sum()),
                                  added=int((tr >= N).sum()), inner_fit=len(fit), inner_val=len(val),
                                  outer=len(test), eligible=int((data["z"][test] >= 0).sum()),
                                  n_orders=info["n_orders"], q_with_pairs=int(n_pair.any(1).sum()),
                                  budgets_with_pairs=int(n_pair.sum()), epochs=int(a["chosen"]),
                                  tried=len(a["inner_curve"]), select_s=info["select_s"],
                                  refit_s=info["refit_s"], predict_s=info["predict_s"],
                                  parameters=sum(v.size for k, v in a.items() if k.startswith("net_"))))
            for phase in ("inner_curve", "curve"):
                for epoch, row in enumerate(a[phase], 1):
                    curves.append(dict(seed=seed, method=m, fold=f, phase=phase, epoch=epoch,
                                       **dict(zip(("total", "main", "set", "direct", "residual",
                                                   "rank", "validation"), row))))
    require(all(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() for p in r.values()), "r")
    savez(out/"r.npz", **r)
    table(out/"train.csv", fold_info)
    table(out/"loss.csv", curves)
    # Only now project the diagnostic orders. No B labels are needed even here.
    xb = read_npz(root/"input/diagnostic.npz", ["positions"])["positions"]
    aux = {"constant": np.zeros((N, 7))}
    for m in AUX:
        for tag, n in (("A", 7), ("B", 5)):
            aux[m+"_mean_"+tag] = np.zeros((N, n))
            if m in ORDER:
                aux[m+"_order_"+tag] = np.zeros((N, n, 4))
        for f in range(5):
            a = read_npz(root/f"fits/{seed}/{f}/{m}/fit.npz")
            tr, ix = a["train"], a["test"]
            aux["constant"][ix] = np.maximum(0, data["ya"][tr]).sum((0, 2))/(len(tr)*SLOTS)
            model = restore(a)
            with torch.inference_mode():
                for tag, b in (("A", None), ("B", xb)):
                    pred, s, t = model(**tensors(data, ix, a, m, auxiliary=True, b=b))
                    require(np.array_equal(pred.sigmoid().numpy(), a["r"]), "positional leakage")
                    s = s if tag == "A" else s[:, 2:]
                    if m == "M2":
                        p = (s.unsqueeze(-1)+t).sigmoid().numpy()
                        valid = SLOTS if tag == "A" else np.full(5, 4)
                        mean = (p*(np.arange(4) < valid[:, None])).sum(-1)/valid
                    else:
                        mean = s.sigmoid().numpy()
                    aux[m+"_mean_"+tag][ix] = mean
                    if m in ORDER:
                        aux[m+"_order_"+tag][ix] = t.numpy()
    require(all(np.isfinite(p).all() for p in aux.values()), "nonfinite diagnostic")
    savez(out/"aux.npz", **aux)
    stage.finish([out/name for name in ("r.npz", "aux.npz", "train.csv", "loss.csv")],
                 predictions=N*len(METHODS), seed=seed)


if __name__ == "__main__":
    root = paths(sys.argv[1])[0]
    for seed in SEEDS[:1] if sys.argv[2] == "first" else SEEDS:
        collate(root, seed)
