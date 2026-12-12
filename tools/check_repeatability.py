"""Sensitivity checks for Figure 5, using the same archived full dictionary.

Run after build_article.py. Requires CPU PyTorch, NumPy, SciPy, and the research archives.
Half fits always use disjoint discovery problems. The shared predictor sees
references from both halves. The separate predictors each see their own half.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch as t
from scipy.optimize import linear_sum_assignment

start = time.time()
t.set_num_threads(12)


def stamp(*args):
    print("t+%.1f" % (time.time() - start), *args, flush=True)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", type=Path)
r = parser.parse_args().results
out = Path(__file__).resolve().parents[1] / "docs/article"
u = r / "learning_units_ica256"
pr = json.loads((r / "reusable_learning_axes/protocol.json").read_text())
src = [
    json.loads(l)["problem_id"]
    for l in (r / "full_batch_rollout_profiles/transfer/source_tokens.jsonl").open()
]
s = {
    k: np.flatnonzero(np.isin(src, pr[k]))
    for k in ["discovery", "validation", "half_a", "half_b", "test"]
}


def get(p):
    return t.load(u / "basis" / p, map_location="cpu", weights_only=True, mmap=True)


h = get("axis_loadings.pt")["target"]
q = get("dual_encoder.pt")["dual"]
b = get("dual_encoder.pt")["bias"]
x = np.load(r / "equal_norm_log_odds_rep_rank8/rep_log_odds.npy", mmap_mode="r")


def take(rows, cols):
    return t.from_numpy(x[np.ix_(rows, cols)]).double()


bank = np.array(pr["bank"])
target = np.array(pr["target"])
observed = np.array(pr["observed"])
av = take(s["validation"], target)
vt_true = av @ q + b
old = t.load(u / "validation/historical_activations.pt", map_location="cpu", weights_only=True)
stamp(
    "validation measured restored absolute error",
    float((vt_true - old["actual"][s["validation"]]).abs().max()),
)
st = json.loads((out / "stability.json").read_text())
orig = {p[0] for p in st["points"] if p[6]}


def load_gram(rows, part):
    """Ridge in the right singular basis of the centered target library."""

    a = bank[np.isin(bank, rows)]
    y = take(a, target)
    y -= y.mean(0)
    raw = take(a, observed)
    obs_mu = raw.mean(0)
    raw -= obs_mu
    scale = raw.square().mean(0).sqrt()
    scale.clamp_min_(scale[scale > 0].median() / 5)
    raw /= scale
    values, v = t.linalg.eigh(y @ y.T)
    keep = values > values[-1] * t.finfo(values.dtype).eps * len(values)
    sv = values[keep].sqrt().flip(0)
    v = v[:, keep].flip(1)
    basis = y.T @ (v / sv)
    g = raw @ raw.T
    g.diagonal().add_(0.01 * g.diagonal().mean())
    decoder = raw.T @ t.linalg.solve(g, v * sv)

    def predict(rows):
        return ((take(rows, observed) - obs_mu) / scale) @ decoder

    if len(a) == 1008:
        pred = predict(s["validation"]) @ (basis.T @ q) + take(a, target).mean(0) @ q + b
        stamp(
            "predicted validation restored absolute error",
            float((pred - old["predicted"][s["validation"]]).abs().max()),
        )
        aa = pred - pred.mean(0)
        bb = vt_true - vt_true.mean(0)
        pc = (aa * bb).sum(0) / aa.norm(dim=0) / bb.norm(dim=0)
        sign = (pred.sign() == vt_true.sign()).double().mean(0)
        np.testing.assert_allclose(pc.numpy(), np.array(st["points"])[:, 4], atol=1e-8)
        np.testing.assert_allclose(sign.numpy(), np.array(st["points"])[:, 5], atol=1e-8)
        stamp(
            "validation corr and sign max differences",
            np.max(np.abs(pc.numpy() - np.array(st["points"])[:, 4])),
            np.max(np.abs(sign.numpy() - np.array(st["points"])[:, 5])),
        )
    if len(a) == 1008 or part == "shared":
        return {k: white(predict(s[k]), basis) for k in ["half_a", "half_b"]}
    return white(predict(rows), basis)


def white(z, basis):
    z -= z.mean(0)
    values, vec = t.linalg.eigh(z.T @ z / len(z))
    sigma = values[-256:].sqrt().flip(0)
    vec = vec[:, -256:].flip(1)
    wh = z @ vec / sigma
    p = basis @ vec
    return (wh, sigma, p, av @ p)


def dec(w):
    v, z = t.linalg.eigh(w @ w.T)
    return ((z * v.clamp_min(1e-15).rsqrt()) @ z.T) @ w


def fit(winfo, seed):
    wh, sig, _p, valid = winfo
    w = dec(t.from_numpy(np.random.RandomState(seed).normal(size=(256, 256))))
    for i in range(1, 601):
        mat = (wh @ w.T).tanh_()
        new = dec(mat.T @ wh / len(wh) - (1 - mat.square()).mean(0)[:, None] * w)
        err = ((new * w).sum(1).abs() - 1).abs().max().item()
        w = new
        if err < 5e-4:
            break
    assert err < 5e-4
    rot = sig[:, None] * w.T
    rot /= rot.norm(dim=0)
    stamp(seed, i, err)
    return rot, valid @ t.linalg.inv(rot).T


def hung(sim):
    ii, j = linear_sum_assignment(abs(sim.numpy()), maximize=True)
    return j, sim[ii, j].numpy()


def results(pair, seed):
    (ha, hb) = pair
    a, va = fit(ha, seed + 1)
    b, vb = fit(hb, seed + 2)
    ai, af = hung((h.T @ ha[2]) @ a)
    bi, bf = hung((h.T @ hb[2]) @ b)
    cross, ab = hung(a.T @ (ha[2].T @ hb[2]) @ b)
    va -= va.mean(0)
    vb -= vb.mean(0)
    cr = ((va / va.norm(dim=0)) * (vb / vb.norm(dim=0))[:, cross]).sum(0).numpy() * np.sign(ab)
    consistent = cross[ai] == bi
    mins = np.minimum(np.minimum(abs(af), abs(bf)), abs(ab[ai]))
    ids = set((np.flatnonzero(consistent & (mins >= 0.7) & (cr[ai] >= 0.6)) + 1).tolist())
    stamp(
        "matches",
        consistent.sum(),
        "loading pass",
        (consistent & (mins >= 0.7)).sum(),
        "stable",
        len(ids),
        "orig overlap",
        len(orig & ids),
        "unit 4",
        mins[3],
        cr[ai][3],
        consistent[3],
    )
    cols = t.tensor(sorted(ids)) - 1
    _q, r = t.linalg.qr(h[:, cols], mode="reduced")
    proj = t.linalg.solve_triangular(r.T, t.eye(len(ids), dtype=r.dtype), upper=False).T
    sel = energy[cols][:, cols]
    stamp("coverage", float((proj.T @ sel @ proj).trace() / denom))
    return {
        "seeds": [seed + 1, seed + 2],
        "unit_ids": sorted(ids),
        "coverage": float((proj.T @ sel @ proj).trace() / denom),
        "unit_004": {
            "min_cosine": float(mins[3]),
            "correlation": float(cr[ai][3]),
            "consistent": bool(consistent[3]),
        },
    }


test = take(s["test"], target)
test -= test.mean(0)
denom = t.sum(test * test)
dots = test @ h
energy = dots.T @ dots
# Uniform random subsets of the same frozen dictionary. Compute the QR
# projections in the orthonormal 256-dimensional PCA coordinate system.
rot = get("ica_rotation.pt")["rotation"]
pc = get("pca_basis.pt")["basis"]
test_pc = test @ pc
cov = test_pc.T @ test_pc
rng = np.random.default_rng(404)
ix = t.tensor(np.array([rng.choice(256, len(orig), replace=False) for _ in range(500)]))
basis = t.linalg.qr(rot.T[ix].transpose(-2, -1), mode="reduced").Q
random_coverage = (basis * (cov @ basis)).sum(dim=(1, 2)) / denom
report = {"random_seed": 404, "random_coverage": random_coverage.tolist(), "runs": []}
del test, basis
stamp("initial")
assert not set(s["half_a"]) & set(s["half_b"])
assert all(len(set(s[half]) & set(bank)) == 504 for half in ("half_a", "half_b"))
assert not set(s["discovery"]) & (set(s["validation"]) | set(s["test"]))
shared = load_gram(s["discovery"], None)
stamp("shared prepared")
indep = {k: load_gram(s[k], k) for k in ("half_a", "half_b")}
stamp("indep prepared")
balanced = np.concatenate(
    [
        np.random.default_rng(20261208 + j).choice(bank[np.isin(bank, s[k])], 252, replace=False)
        for j, k in enumerate(["half_a", "half_b"])
    ]
)
shared_half = load_gram(balanced, "shared")
stamp("shared 504 prepared")
for i in range(3):
    for pair, kw in [(shared, "shared"), (shared_half, "shared504"), (indep, "independent")]:
        stamp("starting", kw)
        trial = results([pair["half_a"], pair["half_b"]], pr["seed"] + i * 10)
        report["runs"].append(dict(predictor=kw, **trial))
(out / "repeatability.json").write_text(
    json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
)
