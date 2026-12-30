"""Independent paper-release checks. Do not change the fitted artifacts during review."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from . import cost, doc_backend, evaluate, p0_pairs, p1_plots, plots, verify_design, verify_metrics, verify_p0
from .common import (DATASETS, check_files, inventory, require, roots, sealed,
                     sha, table, verify as verify_file)
from .train import freeze


def media(path):
    if path.suffix == ".pdf":
        result = subprocess.check_output(["pdfinfo", str(path)], text=True)
        require("Pages:" in result and int(result.split("Pages:")[1].split()[0]) == 1, "PDF")
    if path.suffix == ".png":
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            require(image.width >= 1200 and image.height >= 600, "image resolution")
            spread = np.ptp(np.asarray(image.convert("RGB")).astype(float))
            require(spread > 100, "blank plot")


def publication_files(out):
    """Reject unexpected artifact types, question columns, local paths and credentials."""
    banned = {"qid", "split", "question", "answers", "title", "text", "paragraph_ids", "prompt",
              "prediction", "p", "z", "probability", "url", "token_ids", "original_ranks", "article_id"}
    for path in out.iterdir():
        require(path.is_file() and path.suffix in {".csv", ".md", ".png", ".pdf", ".json"},
                "unexpected release file")
        if path.suffix in (".png", ".pdf"):
            media(path)
        else:
            text = path.read_text()
            require(all(x not in text for x in ("/media/", "/home/", "BEGIN PRIVATE KEY",
                                                "api_key", "Bearer ", "127.0.0.1:")), "private field")
            if path.suffix == ".csv":
                header = text.partition("\n")[0].split(",")
                require(not (banned & set(header)) and len(header) == len(set(header)), "private or duplicate CSV field")
    return len(list(out.glob("*.png"))), len(list(out.glob("*.pdf")))


def summaries(work, out):
    """Regenerate public tables and figures in isolation, compare byte hashes."""
    with tempfile.TemporaryDirectory(dir=work) as d:
        folder = Path(d)
        p0_pairs.contrasts(work, folder)
        plots.p0_figures(out, folder)
        evaluate.design_tables(work, folder)
        evaluate.summarize_predictions(work, folder, save_draws=False)
        cost.provenance(work, folder)
        evaluate.export(folder/"cost.csv", cost.costs(work))
        p1_plots.draw(work, folder, folder)
        hashes = inventory(folder, list(folder.iterdir()))
        check_files(out, hashes)
    # verify_p0 separately reconstructs nine tables from slots.
    p0_names = set(sealed(work/"p0.json")["artifacts"])
    public = {p.name for p in out.iterdir() if p.suffix != ".md" and p.name != "checks.csv"}
    require(public == set(hashes) | p0_names, "unverified release files")
    return len(public)


def auxiliary(work, out):
    data = evaluate.read_csv(out/"folds.csv")
    fine = [row for row in data if row["dataset"] != "all"]
    require(len(fine) == 25 and sum(int(row["pairs"]) for row in fine) == 3476, "effective pairs")
    fits = evaluate.read_csv(out/"convergence.csv")
    require(sum(r["converged"] == "1" for r in fits) == 135, "convergence")
    regular = [r for r in fits if r["method"] != "E4-shuffle"]
    require(len(regular) == 45 and len(fits) == 145, "number of fits")
    flags = [int(r["singletons"]) for r in fits]
    if (work/"early/complete.json").is_file():
        early = sealed(work/"early/complete.json")
        check_files(work/"early", early["artifacts"])
        for path in (work/"early/models").glob("*.npz"):
            require(sha(path) == sha(work/"fit/models"/path.name), "unchanged early model")
        first = evaluate.read_csv(work/"early/within.csv")
        final = {(r["method"], ""): r for r in evaluate.read_csv(out/"metric_intervals.csv")
                 if r["metric"] == "within" and r["dataset"] == "all"}
        final.update({(r["left"], r["right"]): r for r in evaluate.read_csv(out/"paired.csv")
                      if r["metric"] == "within" and r["dataset"] == "all"})
        require(len(first) == 9 and all(r[k] == final[r["left"], r["right"]][k] for r in first
                for k in ("value", "low", "high", "valid", "invalid")), "early score agreement")
    smoke_max = 0.
    for name in ("E0", "E1", "identity"):
        paths = [work/s/f"models/{name}_fold0.npz" for s in ("smoke_fit", "fit")]
        with np.load(paths[0]) as a, np.load(paths[1]) as b:
            require(all(np.array_equal(a[k], b[k]) for k in a.files if k != "p"), "smoke/full")
            smoke_max = max(smoke_max, float(np.max(np.abs(a["p"]-b["p"]))))
    require(smoke_max < 1e-12, "smoke/full p")
    # Re-bin independently using lexical tie breaks and explicit boundaries.
    keys, ds, fold, y, za, pred = evaluate.read_oof(work)
    bins = {(r["dataset"], r["method"], int(r["bin"])): r
            for r in evaluate.read_csv(out/"calibration.csv")}
    for name, p in pred.items():
        for d in ("all", *DATASETS):
            ix = [i for i in range(len(p)) if d in ("all", ds[i])]
            order = sorted(ix, key=lambda i: (p[i], keys[i]))
            n, extra = divmod(len(ix), 10)
            for j in range(10):
                width = n+int(j < extra)
                members, order = order[:width], order[width:]
                r = bins[d, name, j+1]
                require(len(members) == int(r["n"]) and sum(y[members]) == int(r["positives"]) and
                        abs(p[members].mean()-float(r["mean_score"])) < 1e-12 and
                        abs(y[members].mean()-float(r["observed"])) < 1e-12, "reliability bins")
    costs = evaluate.read_csv(out/"cost.csv")
    require(not any(int(row[k]) for row in costs for k in ("retrieval_calls", "generation_calls",
                                                            "judge_calls")), "offline calls")
    return dict(effective_groups=len(fine), invalid_groups=sum(r["valid_pair_group"] == "0" for r in fine),
                converged=135, singleton_assignments=sum(flags), smoke_full_p_error=smoke_max,
                calibration_bins=len(bins))


def verify(work, out):
    frozen = freeze(work)
    verify_file(out/"frozen_config.json", frozen)
    info = sealed(work/"audit/complete.json")
    check_files(work/"audit", info["artifacts"])
    verified = verify_p0.outcome_audit(work)
    verify_p0.verify_tables(work, out)
    checks = dict(questions=len(verified), unique_terminals=info["valid"], original_orders=8*len(verified),
                  **info["duplicates"], frozen_sha256=frozen)
    if (work/"bge/cuda/device.json").is_file():
        plan, spec, signature = doc_backend.check_device(work)
        root = work/"bge"
        run = sealed(root/"complete.json")
        dense = sealed(work/"features/dense.json")
        require(run["signature"] == signature and run["docs"] == plan["count"] and
                dense["documents"] == sha(root/"complete.json") and
                len(run["files"]) == plan["shards"] and all(p.startswith("cuda/shards/") for p in run["files"]),
                "mixed or incomplete document backend")
        checks.update(document_backend=spec["device"], document_count=run["docs"],
                      document_fixed_error=run["max_abs"], device_manifest=signature)
        if "cpu_partial" in run:
            prior = run["cpu_partial"]
            check_files(root, prior["files"])
            count, error = 0, 0.
            differences = np.zeros((plan["count"], 1024), dtype=np.float32)
            seen = np.zeros(plan["count"], dtype=bool)
            per_vector, cosine_error = [], 0.
            for name in prior["files"]:
                with np.load(root/name) as a, np.load(root/"cuda"/name) as b:
                    require(np.array_equal(a["ix"], b["ix"]), "cross-device control alignment")
                    count += len(a["ix"])
                    ix = a["ix"]
                    require(not seen[ix].any(), "duplicate CPU control")
                    seen[ix] = True
                    x, y = [v["vectors"].astype(np.float64) for v in (a, b)]
                    differences[ix] = x-y
                    per_vector.extend(abs(x-y).max(axis=1))
                    error = max(error, float(np.max(abs(x-y))))
                    similarity = (x*y).sum(1)/(np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1))
                    cosine_error = max(cosine_error, float(np.max(1-similarity)))
            require(count == prior["docs"] and error == prior["max_abs"], "cross-device error")
            with np.load(work/"features/basic.npz") as basic:
                lookup, q = basic["docs"], basic["Q"].astype(float)
            score_error = max(float(np.max(abs(differences[i].astype(float) @ query)))
                              for i, query in zip(lookup, q, strict=True))
            # Descriptive only. The prospective tolerance applies to the fixed batch.
            checks.update(cpu_control_docs=count, cpu_control_max_abs=error,
                          cpu_control_p95_abs=np.percentile(per_vector, 95),
                          cpu_control_over_1e_minus_5_count=int((np.array(per_vector) > 1e-5).sum()),
                          cpu_control_max_cosine_distance=cosine_error,
                          cpu_control_positions=int(seen[lookup].sum()), cpu_control_max_score_error=score_error)
    checks.update(verify_design.verify_features(work))
    checks.update(verify_design.verify_models(work))
    checks.update(verify_metrics.verify_all(work, out))
    checks.update(auxiliary(work, out))
    checks.update(regenerated_files=summaries(work, out))
    png, pdf = publication_files(out)
    require(png == pdf == 9, "figure count")
    checks.update(png=png, pdf=pdf)
    table(out/"checks.csv", (dict(check=name, value=result,
                                  status="MEASURED" if name.startswith("cpu_control_") else "PASS")
                             for name, result in checks.items()))
    print("PASS", checks)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify(*roots(sys.argv[1]))
