"""Export the compact static data behind the Learning Footprints article.

Usage: python tools/build_article.py ../math_learning_profiles/results
Requires numpy, CPU torch, and the original archives. Does not modify the inputs.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

DOCS = Path(__file__).resolve().parents[1] / "docs"
DATA = DOCS / "data"
OUT = DOCS / "article"
COMPONENTS = ["total", "rep", "error"]
DOMAINS = [
    "gsm8k_rollout",
    "gsm8k_reference",
    "hard_math_rollout",
    "hard_math_reference",
    "instruction_sft",
    "pretraining_text",
    "code_sft",
]
MODELS = [
    "qwen_math",
    "olmo2",
    "gemma2_it",
    "olmo3_00000",
    "olmo3_01000",
    "olmo3_30000",
    "olmo3_45000",
]
EXAMPLES = [99570, 98139, 99092]


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def tensor(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def write(name, data):
    (OUT / name).write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )


def metrics(row):
    return [
        float(row[k]) for k in ("median_cosine", "pooled_relative_l2", "gain_over_reference_mean")
    ]


def probe_split(probes):
    # rollout_learning_axes.split_probes. The legacy split is by problem, stratified by origin.
    rng = np.random.default_rng(5092026)
    problems = np.array([p["problem_id"] for p in probes])
    origins = np.array([p["source"] for p in probes])
    selected = []
    for origin in np.unique(origins):
        keys = np.unique(problems[origins == origin])
        selected.extend(rng.permutation(keys)[: max(1, round(0.25 * len(keys)))])
    mask = np.isin(problems, selected)
    assert mask.sum() == 10384 and (~mask).sum() == 32770
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def ridge(ref, obs, targets, query, *, return_weights=False):
    # Same precision, reference-only statistics, and penalty as multi_model_profile_prediction.
    x, y = ref[:, obs], ref[:, targets]
    mu = x.double().mean(0).float()
    rms = x.double().square().mean(0).sqrt().float()
    scale = rms.clamp_min(rms[rms > 0].median() / 5)
    bank = (x - mu) / scale
    gram = (bank @ bank.T).double()
    gram.diagonal().add_(gram.diagonal().mean().clamp_min(1e-12) * 0.01)
    cross = ((query[:, obs] - mu) / scale) @ bank.T
    alpha = torch.cholesky_solve(cross.T.double(), torch.linalg.cholesky(gram)).T.float()
    mean = y.double().mean(0).float()
    prediction = alpha @ (y - mean) + mean
    if return_weights:
        return prediction, mean, alpha
    return prediction, mean


def scores(actual, pred, mean):
    t, p = actual.double(), pred.double()
    sq = (p - t).square().sum()
    cosine = (p * t).sum(1) / (t.norm(dim=1) * p.norm(dim=1)).clamp_min(1e-30)
    return [
        cosine.median().item(),
        (sq / t.square().sum()).sqrt().item(),
        1 - (sq / (t - mean).square().sum()).item(),
    ]


def excerpt(key, pos, token_id):
    data = read(DATA / "contexts" / (key + ".json"))
    pieces = data["pieces"]
    return [token_id, "".join(pieces[:pos])[-60:], pieces[pos], "".join(pieces[pos + 1 :])[:32]]


def sweep(root):
    trend = root / "log_odds_sgd_trend"
    path = trend / "domains"
    probes = lines(path / "probe_tokens.jsonl")
    coords = read(DATA / "probe-index.json")
    assert [x[2] for x in coords] == [p["token_id"] for p in probes]
    obs, targets = probe_split(probes)
    panels = read(trend / "panels.json")["domains"]
    sources = read(path / "source_selection.json")
    ix = {r["token_id"]: i for i, r in enumerate(sources)}
    refs, test = [[ix[t] for t in panels[k]] for k in ("reference", "test")]
    assert len(set(refs)) == len(set(test)) == 1000
    assert np.load(path / "committed.npy").all()
    groups = [{sources[i]["problem_id"] for i in ids} for ids in (refs, test)] + [
        {probes[i]["problem_id"] for i in ids} for ids in (obs, targets)
    ]
    assert sum(map(len, groups)) == len(set().union(*groups))
    assert [s["token_id"] for s in sources] == read(path / "profiles_done.json")["source_ids"]
    archive = {c: np.load(path / (c + ".npy"), mmap_mode="r") for c in COMPONENTS}
    ref, query = [torch.from_numpy(archive["total"][ind]) for ind in (refs, test)]
    truth = query[:, targets]
    recorded = next(
        metrics(r)
        for r in table(trend / "analysis/source_transfer_full.csv")
        if r["component"] == "total" and r["source_domain"] == "all" and r["bank"] == "mixed"
    )
    pred, mean, weights = ridge(ref, obs, targets, query, return_weights=True)
    np.testing.assert_allclose(scores(truth, pred, mean), recorded, atol=2e-6)
    print("Full-budget replication", recorded, flush=True)
    # Keep examples paired to the same measured source in the scan and in the transfer matrix.
    base = np.load(path / "baseline_log_odds.npy")
    scan = {t: (k, p, t) for k, p, t in read(DATA / "scan-index.json")}
    examples, recipes = [], []
    for token in EXAMPLES:
        i = ix[token]
        x = archive["total"][i]
        np.testing.assert_allclose(x, archive["rep"][i] + archive["error"][i], atol=2e-8)
        pos = np.argsort(-x)
        hits = [int(j) for j in [*pos[:4], *pos[:-5:-1]]]

        def probe(j, x=x, i=i):
            return [
                *excerpt(*coords[j]),
                float(base[j]),
                float(x[j]),
                float(archive["rep"][i, j]),
                float(archive["error"][i, j]),
            ]

        # A contiguous stretch of one held-out response, plus the complete row's held-out scores.
        row = test.index(i)
        values = pred[row].numpy()
        start = np.argmax(abs(x[targets]))
        keys = np.array([coords[j][0] for j in targets])
        same = np.flatnonzero(keys == keys[start])
        off = max(0, min(len(same) - 60, start - same[0] - 30))
        show = same[off : off + 60]
        # Keep the largest signed terms at each shown target, with the other
        # references accounted for as one residual. No refit when changing targets.
        coefs = weights[row].double().numpy()
        centered = (ref[:, targets[show]] - mean[show]).double().numpy()
        terms = coefs[:, None] * centered
        np.testing.assert_allclose(terms.sum(0) + mean[show].numpy(), values[show], atol=1e-7)
        steps = []
        for col, j in enumerate(show):
            ids = np.argsort(-np.abs(terms[:, col]))[:3]
            heavy = [[int(panels["reference"][k]), coefs[k], centered[k, col]] for k in ids]
            steps.append(
                [
                    int(coords[targets[j]][2]),
                    float(mean[j]),
                    heavy,
                    float(terms[:, col].sum() - terms[ids, col].sum()),
                ]
            )
        recipes.append(steps)
        r = scores(truth[row : row + 1], pred[row : row + 1], mean)
        print(token, r, [excerpt(*coords[j]) for j in hits[::4]], flush=True)
        # Preserve all 43,154 effects to ~1/32000 of the largest magnitude for the downloadable probe rows.
        scale = float(np.abs(x).max()) / 32000
        write(
            str(token) + ".json",
            {"scale": scale, "effects": np.rint(x / scale).astype(int).tolist()},
        )
        examples.append(
            {
                "source": excerpt(*scan[token]),
                "probes": [probe(j) for j in hits],
                "scores": r[:2],
                "trace": [
                    [
                        int(coords[targets[j]][2]),
                        probes[targets[j]]["gold_token"],
                        float(x[targets[j]]),
                        float(values[j]),
                    ]
                    for j in show
                ],
            }
        )
    # Two observed and two held-out columns for the annotated matrix in the article.
    source_id = 99570
    row = panels["test"].index(source_id)
    source = archive["total"][ix[source_id]]
    visible = obs[[source[obs].argmax(), source[obs].argmin()]]
    hidden = targets[[source[targets].argmax(), source[targets].argmin()]]
    col = np.concatenate([visible, hidden])
    ids = [coords[j][2] for j in col]
    assert ids == [58097, 67518, 58261, 58269]
    reference_ids = [102469, 102863, 103255]
    assert all([term[0] for term in t[2]] == reference_ids for t in recipes[0] if t[0] in ids[2:])
    write(
        "walkthrough.json",
        {
            "probe_ids": ids,
            "reference_ids": reference_ids,
            "source_id": source_id,
            "measured": [
                archive["total"][ix[t], col].tolist() for t in reference_ids + [source_id]
            ],
            "predicted": pred[row, [int(np.flatnonzero(targets == j)[0]) for j in hidden]].tolist(),
            "weights": [float(weights[row, panels["reference"].index(t)]) for t in reference_ids],
        },
    )
    write("examples.json", examples)
    write("recipes.json", recipes)
    # A new offline budget sweep. No new updates. Three nested draws, identical held-out rows/columns.
    sizes = [64, 128, 256, 512, 1000]
    counts = [128, 512, 1000, 2000, 4000, 8000, 16000, len(obs)]
    trials = []
    for seed in (5092026, 5092027, 5092028):
        rng = np.random.default_rng(seed)
        order, left = rng.permutation(len(refs)), rng.permutation(obs)
        for n in sizes:
            bank = ref[order[:n]]
            for m in counts:
                result = scores(truth, *ridge(bank, left[:m], targets, query))
                if n == len(refs) and m == len(obs):
                    np.testing.assert_allclose(result, recorded, atol=2e-6)
                trials.append([seed, n, m, *result])
        print("Budget trial", seed, trials[-1], flush=True)
    write("budgets.json", {"rows": sizes, "columns": counts, "trials": trials})


def stability(root):
    # Project actual test profiles onto the *joint span* of the selected loadings.
    # The ICA columns are not orthogonal. Summing their individual variances would double count.
    u = root / "learning_units_ica256"
    plan = read(root / "reusable_learning_axes/protocol.json")
    stability = table(u / "validation/axis_stability.csv")
    prediction = [
        x
        for x in table(u / "validation/coefficient_prediction.csv")
        if x["partition"] == "validation" and x["problem"] == "all"
    ]
    assert all(v["converged"] for v in read(u / "basis/done.json")["fits"].values())
    rules = plan["screen"]
    points = []
    for j, (x, y) in enumerate(zip(stability, prediction, strict=True)):
        assert int(x["axis"]) == int(y["axis"]) == j + 1
        assert x["half_a_converged"] == x["half_b_converged"] == "True"
        match = x["match_consistent"] == "True"
        loading = min(float(x["half_loading_cosine"]), float(x["discovery_to_halves_min_abs_cos"]))
        corr = float(x["heldout_coefficient_pearson"])
        pred = float(y["pearson"])
        sign = float(y["sign_agreement"])
        stable = (
            match and loading >= rules["loading_cosine"] and corr >= rules["coefficient_pearson"]
        )
        subset = stable and pred >= rules["pearson"] and sign >= rules["sign_agreement"]
        points.append([j + 1, loading, corr, match, pred, sign, stable, subset])
    assert len(points) == 256
    sources = lines(root / "full_batch_rollout_profiles/transfer/source_tokens.jsonl")
    rows = [j for j, x in enumerate(sources) if x["problem_id"] in plan["test"]]
    assert len(rows) == 6739
    cols = np.array(plan["target"])
    h = tensor(u / "basis/axis_loadings.pt")["target"].numpy()
    matrix = np.load(root / "equal_norm_log_odds_rep_rank8/rep_log_odds.npy", mmap_mode="r")
    raw = matrix[np.ix_(rows, cols)].astype(np.float64)
    raw -= raw.mean(0)
    energy = np.einsum("ij,ij->", raw, raw)
    dual = tensor(u / "basis/dual_encoder.pt")["dual"].numpy()
    np.testing.assert_allclose(h.T @ dual, np.eye(256), atol=1e-9)
    coefficients = raw @ dual
    cover, fixed = [], []
    for ids in (
        np.arange(256),
        [p[0] - 1 for p in points if p[6]],
        [p[0] - 1 for p in points if p[7]],
    ):
        q = np.linalg.qr(h[:, ids])[0]
        cover.append([len(ids), np.square(raw @ q).sum() / energy])
        # Different question: hold original coefficients fixed and delete absent terms.
        residual = raw - coefficients[:, ids] @ h[:, ids].T
        fixed.append(1.0 - np.einsum("ij,ij->", residual, residual) / energy)
        del residual
    np.testing.assert_allclose(fixed[0], cover[0][1], atol=1e-9)
    check = table(u / "validation/reconstruction.csv")[-1]
    np.testing.assert_allclose(cover[0][1], float(check["test_own_centered_coverage"]), atol=1e-9)
    print("Independent projections", cover, flush=True)
    write("stability.json", {"points": points, "cover": cover, "fixed": fixed})


def comparisons(root):
    trend = root / "log_odds_sgd_trend"
    analysis = trend / "analysis"
    protocol = read(trend / "protocol.json")
    panel = read(root / "multi_model_learning_profiles/panel.json")
    assert protocol["measurement"] == "finite"
    assert read(trend / "done.json")["cross_model_scope"] == MODELS
    assert sum(p["split"] == "A" for p in panel["probes"]) == 7775
    assert sum(p["split"] == "B" for p in panel["probes"]) == 2699
    matched = read(trend / "panels.json")["models"]
    within = {}
    for model in MODELS:
        receipt = read(trend / model / "profiles_done.json")
        assert receipt["probes"] == 10474 and receipt["sources"] == 2000
        assert set(receipt["source_ids"]) == set(matched["reference"] + matched["test"])
        rows = table(analysis / ("within_" + model + "_full.csv"))
        assert len(rows) == 120 and all(int(x["references"]) == 1000 for x in rows)
        assert len({(r["component"], r["probe_domain"], r["source_domain"]) for r in rows}) == 120
        for row in rows:
            assert row["donor"] == row["recipient"] == model and row["mode"] == "within"
            key = "/".join([row["component"], row["probe_domain"], row["source_domain"]])
            within.setdefault(key, []).append(metrics(row))
    transfer_rows = {}
    for row in table(analysis / "cross_model_full.csv"):
        if row["source_domain"] != "all" or row["probe_domain"] != "all":
            continue
        donor, recipient = row["donor"], row["recipient"]
        if donor not in MODELS[3:] or recipient not in MODELS[3:]:
            continue
        c = row["component"]
        if donor == recipient:
            assert metrics(row) == within[c + "/all/all"][MODELS.index(recipient)]
        elif donor == MODELS[3] and row["mode"] == "zero_shot":
            transfer_rows[c, recipient] = metrics(row)
    transfer = {c: [transfer_rows[c, m] for m in MODELS[4:]] for c in COMPONENTS}
    overlap_rows = {}
    overlap = {}
    for row in table(analysis / "olmo_dynamics_full.csv"):
        if row["donor"] == MODELS[3]:
            key = row["component"] + "/" + row["rank"]
            overlap_rows[key, row["recipient"]] = float(row["overlap_mean_cos2"])
    for key in sorted({k for k, _ in overlap_rows}):
        overlap[key] = [overlap_rows[key, m] for m in MODELS[3:]]
    cover = {}
    for row in table(trend / "scale_axes/coverage.csv"):
        if row["fit_space"] == row["eval_space"] and row["fit_space"] in [
            "natural_measured",
            "equal",
        ]:
            key = "/".join([row["component"], row["fit_space"], row["method"]])
            bucket = cover.setdefault(key, [])
            assert int(row["rank"]) == 8 * 2 ** len(bucket)
            bucket.append(float(row["centered_variance"]))
    expansion = root / "full_batch_rollout_profiles/target_expansion_100k"
    assert read(expansion / "status.json")["stage"] == "complete"
    by_size = defaultdict(list)
    for row in table(expansion / "prediction_by_budget.csv"):
        if row["scope"] in ("original", "cumulative"):
            by_size[row["component"], int(row["tokens"])].append(
                [float(row["median_cosine"]), float(row["relative_l2"])]
            )
    assert all(len(v) == 4 for v in by_size.values())
    legacy = {
        c: [[m, *np.mean(v, axis=0)] for (k, m), v in sorted(by_size.items()) if k == c]
        for c in COMPONENTS
    }
    assert all(len(rows) == 6 for rows in legacy.values())
    write(
        "comparison.json",
        {
            "domains": DOMAINS,
            "models": MODELS,
            "within": within,
            "transfer": transfer,
            "overlap": overlap,
            "cover": cover,
            "expansion": legacy,
            "lr": protocol["learning_rate"],
        },
    )


def scan(root):
    u = root / "learning_units_ica256"
    info = read(u / "corpus/positions.json")
    scan = tensor(u / "stage2_7000/activations.pt")
    coords = read(DATA / "scan-index.json")
    assert read(u / "stage2_7000/status.json")["state"] == "complete"
    assert [x[2] for x in coords] == scan["token_ids"].tolist() == [r["token_id"] for r in info]
    source = np.array([x["source"] for x in info])
    arrays = [
        scan[k].numpy()
        for k in ("ica_sgd_activation", "ica_equal_activation", "decoder_gold_log_odds")
    ]
    # Use the ranks already published in the explorer, and check the signs and values against the archive.
    cases = {}
    for unit in [3, 4, 6, 43, 75, 98]:
        key = f"{unit:03d}"
        axis = read(DATA / "axes" / (key + ".json"))
        cases[key] = {}
        for arr, signal in zip(arrays, ["sgd", "equal", "impact"]):
            for sign in ("positive", "negative"):
                rows = []
                order = np.argsort(arr[:, unit - 1] * (-1 if sign == "positive" else 1))
                for n, (j, score) in enumerate(axis[signal]["all"][sign][:4]):
                    assert order[n] == j
                    np.testing.assert_allclose(arr[j, unit - 1], score)
                    rows.append([*excerpt(*coords[j]), score])
                cases[key][signal + "/" + sign] = rows
    domain_rms = []
    for arr in arrays:
        assert arr.shape == (7000, 256)
        domain_rms.append(
            [
                np.sqrt(np.mean(np.square(arr[source == domain]), axis=0)).tolist()
                for domain in DOMAINS
            ]
        )
    medians = [
        [np.median(np.abs(arr[source == d]), axis=0).tolist() for d in DOMAINS] for arr in arrays
    ]
    write("scan.json", {"rms": domain_rms, "median": medians, "cases": cases})
    # A real coefficient x decoder calculation for a small set of readable examples.
    indices = {t: j for j, (_, _, t) in enumerate(coords)}
    positions = [96869, 96421, 97927, 99390, 99389, 97042]
    coeff = arrays[0][[indices[t] for t in EXAMPLES]]
    effect = arrays[2][[indices[t] for t in positions]]
    write(
        "composition.json",
        {
            "sources": EXAMPLES,
            "probes": [excerpt(*coords[indices[t]]) for t in positions],
            "coefficients": coeff.tolist(),
            "effects": effect.tolist(),
        },
    )


def reconstruction_score(y, estimate, groups, seed):
    """Energy recovered, with paired resampling of entire source problems."""
    residual = (estimate - y).square().sum(1).numpy()
    energy = y.square().sum(1).numpy()
    blocks = np.array(
        [
            [residual[groups == g].sum(), energy[groups == g].sum()]
            for g in dict.fromkeys(groups)
        ]
    )
    rng = np.random.default_rng(seed)
    samples = blocks[rng.integers(len(blocks), size=(1000, len(blocks)))].sum(1)
    lo, hi = np.quantile(1 - samples[:, 0] / samples[:, 1], [0.025, 0.975])
    return [float(1 - residual.sum() / energy.sum()), len(groups), float(lo), float(hi)]


def reconstruction(root):
    """Figure 8. Fit each dictionary on its own component and score both output paths."""
    path = root / "learning_units_ica256/domain_reconstruction"
    cfg = read(path / "protocol.json")
    first = root / "log_odds_jvp/domains"
    finite = root / "log_odds_sgd_trend/domains"
    raw = root / "source_domain_transfer/transfer"
    sources = lines(raw / "source_tokens.jsonl")
    probes = lines(raw / "probe_tokens.jsonl")
    protocols = [read(d.parent / "protocol.json") for d in (first, finite)]
    for job in protocols:
        assert job["learning_rate"] == cfg["learning_rate"]
        for key in ("checkpoint", "revision"):
            assert job["jobs"]["domains"][key] == cfg[key]
    assert protocols[0]["gradient"] == protocols[1]["gradient"]
    source_ids = np.load(first / "source_ids.npy")
    np.testing.assert_array_equal(source_ids, [v["token_id"] for v in sources])
    np.testing.assert_array_equal(
        np.load(first / "probe_ids.npy"), [p["token_id"] for p in probes]
    )
    fit, hold = probe_split(probes)
    np.testing.assert_array_equal(fit, cfg["fit_probe_columns"])
    np.testing.assert_array_equal(hold, cfg["holdout_probe_columns"])
    np.testing.assert_allclose(
        tensor(first / "base_0.pt")["log_odds"].numpy(),
        np.load(finite / "baseline_log_odds.npy"),
        rtol=3e-5,
        atol=5e-4,
    )
    ix = {token: j for j, token in enumerate(source_ids)}
    committed = np.load(first / "committed.npy")
    banks = {k: [ix[t] for t in v] for k, v in cfg["bank_ids"].items()}
    tests = {k: [ix[t] for t in v] for k, v in cfg["test_ids"].items()}
    assert list(tests) == DOMAINS and list(banks) == [*DOMAINS, "mixed"]
    parts = [{probes[j]["problem_id"] for j in cols} for cols in (fit, hold)]
    for group, split, n in [(banks, "train", 400), (tests, "test", 100)]:
        for name, indices in group.items():
            assert len(set(indices)) == n and all(
                committed[j]
                and sources[j]["bank_partition"] == split
                and (name == "mixed" or sources[j]["source"] == name)
                for j in indices
            )
        parts.append(
            {sources[j]["problem_id"] for rows in group.values() for j in rows}
        )
    assert sum(map(len, parts)) == len(set.union(*parts))
    tx = np.concatenate(list(tests.values()))
    problems = np.array([sources[j]["problem_id"] for j in tx])
    fs = read(finite / "source_selection.json")
    assert np.load(finite / "committed.npy").all()
    assert [v["token_id"] for v in fs] == read(finite / "profiles_done.json")[
        "source_ids"
    ]
    fi = {v["token_id"]: i for i, v in enumerate(fs)}
    paired = {i: fi[source_ids[j]] for i, j in enumerate(tx) if source_ids[j] in fi}
    assert len(paired) == 509 and len(tx) == 700
    for i, j in paired.items():
        assert all(
            fs[j][k] == sources[tx[i]][k]
            for k in ("question_id", "gold_id", "response_token_position")
        )
    groups = {}
    for j, k in enumerate(DOMAINS):
        all_rows = np.arange(j * 100, (j + 1) * 100)
        groups[k] = all_rows, np.array([i for i in all_rows if i in paired])

    rank = cfg["rank"]
    assert rank == 256
    components = ["total", "rep"]
    archive, obs, target, measured = {}, {}, {}, {}
    for c in components:
        archive[c] = np.load(first / (c + ".npy"), mmap_mode="r")
        obs[c] = torch.from_numpy(archive[c][np.ix_(tx, fit)]).double()
        target[c] = torch.from_numpy(archive[c][np.ix_(tx, hold)]).double()
        measured[c] = torch.full_like(target[c], float("nan"))
        actual = np.load(finite / (c + ".npy"), mmap_mode="r")
        measured[c][list(paired)] = torch.from_numpy(
            actual[np.ix_(list(paired.values()), hold)]
        ).double()

    def score(y, estimate, rows):
        return reconstruction_score(
            y[rows], estimate[rows], problems[rows], cfg["seed"]
        )

    scores, agreement = {}, {}
    for c in components:
        for name, (_, rows) in groups.items():
            agreement[c + "/" + name] = score(measured[c], target[c], rows)
        rows = np.array(list(paired))
        agreement[c + "/all"] = score(measured[c], target[c], rows)
    for bank, indices in banks.items():
        held = {
            c: torch.from_numpy(archive[c][np.ix_(indices, hold)]).double()
            for c in components
        }
        for c in components:
            x = torch.from_numpy(archive[c][np.ix_(indices, fit)]).double()
            x -= x.mean(0)
            # Thin SVD via QR. Express each basis vector in reference update coordinates.
            r = torch.linalg.qr(x.T, mode="r").R
            _, sigma, vh = torch.linalg.svd(r, full_matrices=False)
            assert sigma[rank - 1] > sigma[0] * torch.finfo(x.dtype).eps * max(x.shape)
            coeff = vh[:rank].T / sigma[:rank]
            coeff -= coeff.mean(0)
            basis = x.T @ coeff
            torch.testing.assert_close(
                basis.T @ basis, torch.eye(rank, dtype=x.dtype), atol=1e-7, rtol=0
            )
            weights = (obs[c] @ basis) @ coeff.T
            # Reuse the very same decoded update when scoring a common output target.
            for output in components:
                pred = weights @ held[output]
                for domain, (all_rows, rows) in groups.items():
                    for mode, y, sample in [
                        ("natural_jvp", target[output], all_rows),
                        ("matched_jvp", target[output], rows),
                        ("actual_sgd_measured", measured[output], rows),
                    ]:
                        key = f"{c}/{output}/{mode}/{bank}/{domain}"
                        scores[key] = score(y, pred, sample)
            print("Reconstructed", bank, c, flush=True)
    assert len(scores) == 2 * 2 * 3 * 8 * 7
    # Regression check against the original representation-only experiment, including intervals.
    for row in table(path / "metrics.csv"):
        if row["probe_split"] == "holdout" and row["target"] in DOMAINS:
            key = "/".join(["rep", "rep", row["truth"], row["bank"], row["target"]])
            expected = [
                float(row[k])
                for k in (
                    "reconstruction",
                    "sources",
                    "reconstruction_problem_ci_low",
                    "reconstruction_problem_ci_high",
                )
            ]
            np.testing.assert_allclose(scores[key], expected, rtol=0, atol=1e-8)
    write("reconstruction.json", {"scores": scores, "agreement": agreement})


def opening(root):
    """Export one complete, rate-matched set of greedy continuations per unit."""
    protocol = read(root / "learning_units_ica256/protocol.json")
    folder = root.parent / "audits/opening"
    rates = [1, 5, 10, 50, 100]
    favorite = "What is your favorite number from 1 to 9?\n\nSolution: "
    apples = "Question: How many apples are in 3 bags of 5 apples each?\n\nSolution:\nFirst, calculate"
    plus = "Write a sum or a difference using 5 and 10.\n\nAnswer: 10"
    examples = {}
    for unit, filename, prefix, target in (
        (199, "greedy199", apples, " how"),
        (256, "operators-complete256", plus, " +"),
        (60, "complete60", favorite, "3"),
        (20, "complete20", favorite, "5"),
    ):
        control = read(folder / f"valid{unit}.json")["random"]
        assert control != unit and 1 <= control <= 256
        rows = read(folder / f"{filename}.json")
        runs = {}
        for rate in rates:
            runs[rate] = {}
            for arm in ("ordinary", "+", "-", "random+", "random-"):
                (row,) = [r for r in rows[f"{rate}/{arm}"] if r["prefix"] == prefix]
                assert row["finished"] and row["output"].strip()
                assert row["first"] == row["tokens"][0] and 0 < row["p"] < 1
                runs[rate][arm] = dict(text=row["output"], p=row["p"])
        assert runs[100]["+"]["text"].startswith(" how many" if unit == 199 else target)
        assert not runs[100]["ordinary"]["text"].startswith(target)
        examples[unit] = dict(prefix=prefix, target=target, control=control, runs=runs)
    write("opening.json", dict(base_lr=protocol["learning_rate"], rates=rates, examples=examples))


def interventions(root):
    u = root / "learning_units_ica256"
    primary, rates = u / "intervention_20step", u / "intervention_20step_lr"
    tracks, prefix, probability = defaultdict(list), {}, {}
    for x in read(primary / "evaluation_panel.json"):
        prefix.setdefault(x["group"], [x["prefix"], x["target"], x["alternative"]])
    assert all(read(path / "status.json")["state"] == "complete" for path in (primary, rates))
    for x in table(primary / "metrics.csv"):
        key = "/".join([x["unit"], "1", x["group"], x["arm"]])
        assert len(tracks[key]) == int(x["step"])
        tracks[key].append(float(x["gain"]))
    for x in table(rates / "metrics.csv"):
        key = "/".join(["4", x["multiplier"], x["group"], x["arm"]])
        step = int(x["step"])
        if x["metric"] == "outcomes":
            if x["multiplier"] == "1" and x["group"] in prefix:
                np.testing.assert_allclose(tracks[key][step], float(x["delta"]), atol=1e-9)
            else:
                assert len(tracks[key]) == step
                tracks[key].append(float(x["delta"]))
        elif step == 20 and x["metric"] == "probability" and x["group"].startswith("004"):
            probability[key] = float(x["score"])
    assert all(len(row) == 21 and row[0] == 0 for row in tracks.values())
    assert len(prefix) == 9 and len(tracks) == 196 and len(probability) == 80
    write("training.json", {"tracks": tracks, "prefixes": prefix, "probability": probability})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    root = parser.parse_args().results
    torch.set_num_threads(6)
    OUT.mkdir(exist_ok=True)
    opening(root)
    comparisons(root)
    scan(root)
    reconstruction(root)
    interventions(root)
    sweep(root)
    stability(root)
