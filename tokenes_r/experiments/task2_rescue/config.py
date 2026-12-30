"""Prospective specification. No feature can reference Reader or coverage data."""
from .common import K, POS, SEED, SEEDS, SIZES, REPS, PROTOCOL, sha

STOP = ("the a an and or for from with into that this what which who whom whose where "
        "when why how does did was were are has have had").split()
GROUPS = {"E0": ["Q"], "E1": ["Q", "R"], "E2": ["Q", "R", "C"],
          "E3": ["Q", "R", "D"], "E4": ["Q", "R", "D", "S"],
          "E1-65": ["Q", "R65"], "E4+C": ["Q", "R", "D", "S", "C"]}
REFERENCES = ("constant", "identity")
CONTRASTS = (("E4", "E0"), ("E1", "E0"), ("E1", "E1-65"), ("E2", "E1"),
             ("E3", "E1"), ("E4", "E3"), ("E4+C", "E4"), ("E4", "shuffle_mean"))
LOGIT = dict(solver="lbfgs", C=1.0, max_iter=3000, tol=1e-8, random_state=SEED,
             fit_intercept=True, class_weight=None, l1_ratio=0.0)
MIN_STD = 1e-8
THRESHOLD = 0.5
DOC = dict(model="BGE-M3", template="title\ntext", precision="float32", device="cpu",
           max_length=512, truncation_side="right", special_tokens=True,
           normalization="last hidden CLS / L2", batch_size=16, shard_size=256,
           sort="clipped token count then text SHA-256", eval=True)


def prefixes(names):
    return [f"{name}_k{k}" for k in POS for name in names]


SCORES = [f"bm25_{i}" for i in range(1, 65)]
GAPS = [f"gap_{i}_{i+1}" for i in range(1, 64)] + ["entropy_nats"]
COLUMNS = {
    "Q": [f"cls_{j}" for j in range(1024)],
    "R65": SCORES[:1] + GAPS,
    "R": SCORES + GAPS + prefixes(("score_mean", "score_sd", "score_slope")),
    "C": ["unique_terms", "df_zero_fraction", "idf_mean", "idf_sd", "idf_min", "idf_max"],
    "D": prefixes(("max", "mean", "sd", "min", "top3_mean", "first_minus_max")),
    "S": prefixes(("title_cov", "full_cov", "gain", "union_minus_best", "article_ratio",
                   "pair_cos", "mean_nearest_cos", "bridge_ratio")),
}


def specification():
    return dict(protocol=sha(PROTOCOL), seed=SEED, k=K, orders=SIZES, positives="max original positive k",
                eligible="closed wrong after partition", outer="original String.npz x 5",
                columns=COLUMNS, groups=GROUPS, doc=DOC, stop=STOP, references=REFERENCES,
                precision="float64", std_floor=MIN_STD, ddof=0,
                transform="train-only z then divide by sqrt(original block dimension)",
                model=LOGIT, penalty="L2", threshold=THRESHOLD, shuffle_seeds=SEEDS,
                shuffle="one RNG per seed, fold 0..4, train then outer, sorted dataset/batch, "
                        "length and key, blocks of 10 and merge singleton, positive np.roll",
                main="within dataset-fold pair-weighted AUROC, E4 - E0", contrasts=CONTRASTS,
                support="primary and E4 - shuffle mean lower bounds > 0",
                statistics=dict(bootstrap=REPS, seed=SEED, percentiles=[2.5, 97.5],
                                strata_p0=["dataset", "batch"],
                                strata_p1=["dataset", "fold", "z"],
                                unit="question", paired=True, ties=0.5,
                                shuffle="mean of recomputed metrics", reliability_bins=10))
