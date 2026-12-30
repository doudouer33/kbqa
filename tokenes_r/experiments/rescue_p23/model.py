"""Prospectively specified small conditional rescue models and per-question losses."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..task2_rescue.common import require
from .common import CFG, METHODS, SLOTS, T

AUX = METHODS[2:]
ORDER = METHODS[3:]


def names(method):
    require(method in METHODS, "unknown method")
    return ["Q"] if method == "Q-only" else CFG["blocks"]


def fitted_scale(x, ix):
    a = x[ix].astype(np.float64)
    return a.mean(axis=0), a.std(axis=0)


def learn(data, ix, method):
    """Only inspect the current fitting rows, including in the inner fit."""
    params = {}
    for key in names(method):
        params[key+"_mu"], params[key+"_sd"] = fitted_scale(data[key], ix)
    if method in ORDER:
        pos = data["positions"][ix, int(method == "M4")].astype(float)
        # Sentinel/padding slots must not affect the location or scale.
        stats = [fitted_scale(pos[:, j, :n].reshape(-1, pos.shape[-1]), slice(None))
                 for j, n in enumerate(SLOTS)]
        params["pos_mu"], params["pos_sd"] = (np.stack(v)[:, None, :] for v in zip(*stats))
    return params


def transform(a, mu, sd):
    z = np.divide(a-mu, sd, out=np.zeros_like(a, dtype=np.float64), where=sd >= T["min_sd"])
    return np.clip(z, -T["clip_z"], T["clip_z"])


def tensors(data, ix, params, method, auxiliary=False, b=None):
    """Default path has no positional features. Q-only accesses Q alone."""
    blocks = {k: transform(data[k][ix], params[k+"_mu"], params[k+"_sd"]) for k in names(method)}
    dim = sum(x.shape[1] for x in blocks.values())
    x = np.column_stack([a*np.sqrt(dim/(len(blocks)*a.shape[1])) for a in blocks.values()])
    out = {"x": torch.tensor(x, dtype=torch.float32)}
    if auxiliary and method in AUX:
        prefix = np.concatenate((blocks["R"][:, -21:].reshape(-1, 7, 3),
                                 blocks["D"].reshape(-1, 7, 6), blocks["S"].reshape(-1, 7, 8)), -1)
        out["prefix"] = torch.tensor(prefix, dtype=torch.float32)
        if method in ORDER:
            side = int(method == "M4")
            start = 0 if b is None else 2
            source = data["positions"] if b is None else b
            pos = transform(source[ix, side], params["pos_mu"][start:], params["pos_sd"][start:])
            out["positions"] = torch.tensor(pos, dtype=torch.float32)
    return out


class Rescue(nn.Module):
    def __init__(self, dim):
        super().__init__()
        h, width = T["hidden"], T["aux_hidden"]
        self.shared = nn.Sequential(nn.Linear(dim, h), nn.ReLU(), nn.Dropout(T["dropout"]))
        self.main = nn.Linear(h, 1)
        self.context = nn.Sequential(nn.Linear(h + 7 + 17, width), nn.ReLU())
        self.potential = nn.Linear(width, 1)
        self.order = nn.Sequential(nn.Linear(width + len(CFG["positions"]), width),
                                   nn.ReLU(), nn.Linear(width, 1))
        self.register_buffer("budgets", torch.eye(7), persistent=False)

    def forward(self, x, prefix=None, positions=None):
        h = self.shared(x)
        primary = self.main(h).squeeze(-1)
        if prefix is None:
            return primary, None, None
        v = torch.cat((h[:, None].expand(-1, 7, -1), self.budgets.expand(len(x), -1, -1), prefix), -1)
        context = self.context(v)
        s = self.potential(context).squeeze(-1)
        if positions is None:
            return primary, s, None
        # B diagnostics contain only five high budgets.
        e = context[:, -positions.shape[1]:, None].expand(-1, -1, positions.shape[2], -1)
        t = self.order(torch.cat((e, positions), -1)).squeeze(-1)
        return primary, s, t


def masked_mean(value, valid, dim):
    return torch.where(valid, value, 0.).sum(dim) / valid.sum(dim).clamp_min(1)


def pair_loss(t, y):
    """Average all success/failure pairs within k, then non-empty k within q."""
    pairs = (y.unsqueeze(-1) == 1) & (y.unsqueeze(-2) == 0)
    delta = t.unsqueeze(-2) - t.unsqueeze(-1)
    per_k = masked_mean(F.softplus(delta), pairs, (-1, -2))
    return masked_mean(per_k, pairs.any((-1, -2)), 1)


def pair_fraction(y):
    valid = (y == 1).any(-1) & (y == 0).any(-1)
    return valid.any(-1).float().mean().item()


def losses(method, predictions, z, y=None, fraction=0.):
    """Return unweighted components then total. Loss 0 is exclusively for a masked term."""
    logit, s, t = predictions
    main = F.binary_cross_entropy_with_logits(logit, z)
    avg = direct = residual = rank = main.new_zeros(())
    if method in AUX:
        valid = y >= 0
        mean = masked_mean(y, valid, 2)
        if method == "M2":
            bce = F.binary_cross_entropy_with_logits(s.unsqueeze(-1)+t, y.clamp_min(0), reduction="none")
            direct = masked_mean(bce, valid, 2).mean()
        else:
            avg = F.binary_cross_entropy_with_logits(s, mean)
            if method in ORDER:
                raw = torch.tanh(t)
                centered = raw - masked_mean(raw, valid, 2).unsqueeze(-1)
                sq_err = (centered-(y-mean.unsqueeze(-1)))**2
                residual = masked_mean(masked_mean(sq_err, valid, 2), valid.sum(2) > 1, 1).mean()
                if method in ("M3", "M4") and fraction:
                    # Whole-fit denominator makes minibatch gradients unbiased even for sparse pairs.
                    rank = pair_loss(t, y).mean()/fraction
    total = (main + T["set_weight"]*avg + T["direct_weight"]*direct
             + T["residual_weight"]*residual + T["rank_weight"]*rank)
    return torch.stack((total, main, avg, direct, residual, rank))
