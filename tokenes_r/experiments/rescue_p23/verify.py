"""Independent, no-refitting-on-outcomes verification of P2/P3."""
import sys

from ..task2_rescue.common import table
from .common import SEEDS, load_a, paths, policy_data, read_npz, validated
from .verify_models import Checks, check_fixed, check_logit, check_neural
from .verify_stats import compare_p2, compare_p3


def verify(root, part):
    seeds = SEEDS[:1] if part == "first" else SEEDS
    for name in ("input", "fixed", "history", "control", "source_check", "stats/control/classification",
                 f"stats/{part}/classification", f"stats/{part}/mechanism", f"stats/{part}/routing"):
        validated(root, name)
    data = load_a(root)
    checks = Checks()
    check_logit(root, data, checks)
    check_fixed(root, data, checks)
    check_neural(root, seeds, data, checks)
    boot = read_npz(root/"input/draws.npz")
    compare_p2(root, part, seeds, data, boot, checks)
    compare_p3(root, part, seeds, policy_data(root), boot, checks)
    table(root/f"stats/{part}/checks.csv", checks.items.values())
    print("verified", part, len(checks.items), "categories",
          sum(r["comparisons"] for r in checks.items.values()), "comparisons", flush=True)


if __name__ == "__main__":
    verify(paths(sys.argv[1])[0], sys.argv[2])
