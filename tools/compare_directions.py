"""Reproduce the split-half comparison using the original research code and archives.

Run with python tools/compare_directions.py ../math_learning_profiles/results
The rank-256 ICA point uses the frozen explorer fit, including its original
initialization and axis numbering. No model forward passes are needed.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch


def matched_cosines(rows):
    """A negative sentinel excludes failed assignments and coefficient checks at every cutoff."""
    return np.array(
        [
            min(
                float(row["discovery_to_halves_min_abs_cos"]),
                float(row["half_loading_cosine"]),
            )
            if str(row["match_consistent"]) == "True"
            and float(row["heldout_coefficient_pearson"]) >= 0.60
            else -1.0
            for row in rows
        ]
    )


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def varimax(axes):
    # Same objective and tolerance as learning_function_discovery.varimax.
    # Allow more iterations for the high ranks and verify convergence.
    rotation = torch.eye(axes.shape[1], dtype=axes.dtype)
    previous = 0.0
    for step in range(1, 1201):
        loadings = axes @ rotation
        update = axes.T @ (loadings.pow(3) - loadings * loadings.square().mean(dim=0))
        u, singular, vh = torch.linalg.svd(update, full_matrices=False)
        rotation = u @ vh
        objective = float(singular.sum())
        if abs(objective - previous) < 1e-7 * max(objective, 1e-20):
            return rotation, step
        previous = objective
    raise RuntimeError("Varimax did not converge")


def run(root):
    sys.path.insert(0, str(root.parent))
    import learning_units_ica256_basis as basis
    from log_odds_rep_rank8 import coordinates
    from reusable_learning_axes import stability

    torch.set_num_threads(12)
    plan = json.loads((root / "reusable_learning_axes/protocol.json").read_text())
    archive = root / "equal_norm_log_odds_rep_rank8"
    matrix = np.load(archive / "rep_log_odds.npy", mmap_mode="r")
    with (
        root / "full_batch_rollout_profiles/transfer/source_tokens.jsonl"
    ).open() as f:
        problems = [json.loads(line)["problem_id"] for line in f]
    groups = ("discovery", "half_a", "half_b")
    split = {
        key: np.flatnonzero(np.isin(problems, plan[key]))
        for key in (*groups, "validation", "test")
    }
    assert not set(split["half_a"]) & set(split["half_b"])
    assert set(split["half_a"]) | set(split["half_b"]) == set(split["discovery"])
    assert not set(split["discovery"]) & set(split["validation"])
    assert [len(x) for x in split.values()] == [39971, 20042, 19929, 6550, 6739]
    assert not set(split["test"]) & (set(split["discovery"]) | set(split["validation"]))
    z, v, _, baseline, _ = coordinates(matrix, plan, torch.device("cpu"))
    val = split["validation"]
    measured = torch.cat(
        [
            (torch.from_numpy(matrix[np.ix_(rows, plan["target"])]).double() - baseline)
            @ v
            for rows in np.array_split(val, 16)
        ]
    ).numpy()
    pcs = {}
    for key in groups:
        x = z[split[key]]
        mean = x.mean(0)
        x -= mean
        _, vec = torch.linalg.eigh(x.T @ x / len(x))
        pcs[key] = mean.numpy(), vec[:, -256:].flip(1)

    test = torch.from_numpy(matrix[np.ix_(split["test"], plan["target"])]).double()
    test -= test.mean(0)
    energy = float(test.square().sum())

    def coverage(directions):
        # Least squares per centered footprint, even for nonorthogonal ICA directions.
        q = torch.linalg.qr(directions, mode="reduced").Q
        return float((test @ q).square().sum()) / energy

    out = Path(__file__).resolve().parents[1] / "docs/article"
    results = {"ranks": [8, 16, 32, 64, 128, 256], "pca": [], "ica": [], "varimax": []}
    results["varimax_iterations"] = []
    methods = ("pca", "ica", "varimax")
    results["coverage"] = {key: [] for key in methods}
    results["thresholds"] = [i / 100 for i in range(70, 101)]
    results["sweep"] = {key: [] for key in methods}
    for rank in results["ranks"]:
        iterations = []
        for method in methods:
            if rank == 256 and method == "ica":
                rows = read_rows(
                    root / "learning_units_ica256/validation/axis_stability.csv"
                )
                points = json.loads((out / "stability.json").read_text())["points"]
                np.testing.assert_array_equal(
                    matched_cosines(rows) >= 0.70, [row[6] for row in points]
                )
                h = torch.load(
                    root / "learning_units_ica256/basis/axis_loadings.pt",
                    map_location="cpu",
                    weights_only=True,
                )["target"]
            else:
                fits = []
                for j, key in enumerate(groups):
                    offset, vec = pcs[key]
                    axes = vec[:, :rank]
                    if method == "ica":
                        basis.RANK = rank
                        fit = basis.ica_fit(z, v, split[key], plan["seed"] + j)
                        assert fit["converged"]
                    else:
                        if method == "varimax":
                            rotation, steps = varimax(v @ axes)
                            print(method, rank, key, steps, flush=True)
                            iterations.append(steps)
                            axes = axes @ rotation
                        fit = {"atoms": axes.numpy(), "offset": offset}
                    fits.append(fit)
                rows = stability(
                    *fits, z[val].numpy(), measured, {"method": method, "rank": rank}
                )
                h = v @ torch.from_numpy(fits[0]["atoms"])
            assert len(rows) == rank
            scores = matched_cosines(rows)
            sweep = [int((scores >= c).sum()) for c in results["thresholds"]]
            results[method].append(sweep[0])
            results["sweep"][method].append(sweep)
            frac = coverage(h[:, scores >= 0.70])
            results["coverage"][method].append(frac)
            print(
                rank,
                method,
                sweep[0],
                frac,
                sweep[20],
                sweep[25],
                sweep[28],
                flush=True,
            )
            if rank == 256:
                np.testing.assert_allclose(coverage(h), 0.9817990846, atol=1e-8)
                if method in ("ica", "varimax"):
                    expected = {"ica": (96, 72, 43, 24), "varimax": (190, 82, 28, 5)}
                    assert (sweep[0], sweep[20], sweep[25], sweep[28]) == expected[
                        method
                    ]
                    np.testing.assert_allclose(
                        frac,
                        0.9400051041 if method == "ica" else 0.8217275300,
                        atol=1e-8,
                    )
        results["varimax_iterations"].append(iterations)
    (out / "directions.json").write_text(
        json.dumps(results, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    run(parser.parse_args().results.resolve())
