"""Same-parameter-direction receiver error/response controls for Appendix 3-D."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import torch
from safetensors import safe_open

from .common import DOMAINS, SGD_LR, SEED, require, write_csv, write_json
from .measurement import (
    features,
    head_margins,
    load_model,
    loss,
    model_input_device,
    pack,
    source_row,
    span_map,
    tensor_batch,
)
from .panels import load_panel
from .predictors import score


@torch.no_grad()
def load_weights(model, path):
    """Change receiver parameters in-place between stages with identical model structure."""
    # Shards may omit an alias of the tied embedding. Writing through either
    # named alias updates the same storage, with no duplicate application of u.
    expected = {name: p for name, p in model.named_parameters(remove_duplicate=False)}
    loaded = set()
    groups = {p.data_ptr() for p in expected.values()}
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in expected:
                    param = expected[key]
                    v = f.get_tensor(key)
                    if param.shape != v.shape:
                        raise ValueError(f"Receiver tensor shape changed at {key}")
                    param.copy_(v)
                    loaded.add(param.data_ptr())
    if loaded != groups:
        raise ValueError(f"Receiver checkpoint does not match parameters in {path}")


def run(cfg, name):
    label = name.removeprefix("error-exchange-")
    trained = Path(cfg["output"]) / "checkpoints" / label
    require(trained / "done.json")
    paths = sorted(
        (p for p in trained.iterdir() if re.fullmatch(r"step-\d+", p.name)),
        key=lambda p: int(p.name.split("-")[1]),
    )
    panel, encoded, signature = load_panel(cfg, "aligned", label)
    gen = np.random.default_rng(SEED)
    target = []
    sources = []
    for domain in DOMAINS:
        valid = [
            p
            for p in panel["probes"]
            if p["domain"] == domain
            and p["split"] == "B"
            and p["positions"][signature][1] - p["positions"][signature][0] == 1
        ]
        target.extend(
            valid[i] for i in gen.choice(len(valid), min(32, len(valid)), replace=False)
        )
        test = [
            p
            for p in panel["sources"]
            if p["domain"] == domain and p["split"] == "test"
        ]
        sources.extend(
            test[i] for i in gen.choice(len(test), min(4, len(test)), replace=False)
        )
    model = load_model(cfg, paths[0])
    params = list(model.parameters())
    batches = list(
        pack(
            span_map({**panel, "probes": target}, signature, encoded),
            2048,
            model_input_device(model),
        )
    )
    owners = torch.cat([b[5] for b in batches])
    gold = torch.cat([b[4] for b in batches])
    baselines = {}
    for path in paths:
        load_weights(model, path)
        h = features(model, batches)
        margin = head_margins(model, h, gold)
        baselines[path] = (h, margin, torch.sigmoid(-margin))
    keep = torch.stack([item[2] for item in baselines.values()]).min(0).values >= 1e-5
    if not bool(keep.any()):
        raise ValueError("No probes pass the common error-mass mask")
    output = Path(cfg["output"]) / name
    write_json(
        output / "protocol.json",
        dict(
            model=label,
            steps=[p.name for p in paths],
            source_ids=[r["id"] for r in sources],
            probe_ids=[target[i]["id"] for i in owners[keep].tolist()],
            step_size=SGD_LR,
            direction="each source CE gradient computed at step 0 once and used unchanged at every receiver",
            proxy="first-order loss improvement = (1-p_gold) * finite gold-log-odds response",
            mask="single native token target spans, error mass >= 1e-5 at every receiver",
            target_order="physical query order in returned metrics",
        ),
    )
    reports = []
    for s in sources:
        load_weights(model, paths[0])
        model.zero_grad(set_to_none=True)
        loss(
            model,
            tensor_batch(
                [source_row(s, signature, encoded)], model_input_device(model)
            ),
        ).backward()
        update = [p.grad.detach().cpu() * (-SGD_LR) for p in params]
        model.zero_grad(set_to_none=True)
        base_m = base_e = None
        for path in paths:
            load_weights(model, path)
            with torch.no_grad():
                for param, change in zip(params, update, strict=True):
                    param.add_(change.to(param.device))
            _, old, error = baselines[path]
            actual = head_margins(model, features(model, batches), gold)
            response = actual - old
            true_ce = torch.nn.functional.softplus(-old) - torch.nn.functional.softplus(
                -actual
            )
            if path == paths[0]:
                base_m, base_e = response, error
            group = {
                "current_error_current_response": error * response,
                "frozen_error_current_response": base_e * response,
                "current_error_frozen_response": error * base_m,
                "frozen_error_frozen_response": base_e * base_m,
            }
            for cell, val in group.items():
                metrics = score(true_ce[keep].numpy()[None], val[keep].numpy()[None])
                reports.append(
                    dict(
                        source=s["id"],
                        domain=s["domain"],
                        step=int(path.name.split("-")[1]),
                        cell=cell,
                        **metrics,
                    )
                )
        write_csv(output / "fixed_direction_exchange.csv", reports)
        print(f"{label}: verified shared update for source {s['id']}", flush=True)
