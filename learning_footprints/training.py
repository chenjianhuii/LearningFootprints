"""New SFT trajectory and frozen/refitted predictors (Appendix D)."""
from __future__ import annotations
import os
import random
from pathlib import Path
import numpy as np
from huggingface_hub import snapshot_download
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .common import checkpoint,digest,read_json,require,write_json,write_csv
from .measurement import measure
from .panels import problem_key,load_panel
from .data import NUMINA as NUMINA_SPEC,GSM as GSM_SPEC
NUMINA=NUMINA_SPEC[:2]
GSM=GSM_SPEC[:2]
def examples(repo, rev, pattern, columns):
    cache = Path(
        snapshot_download(
            repo,
            revision=rev,
            repo_type="dataset",
            allow_patterns=[pattern],
            local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
        )
    )
    for path in sorted(cache.glob(pattern)):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
            yield from batch.to_pylist()

def prepare(cfg, name):
    panel = read_json(Path(cfg["output"]) / "panels" / "aligned" / "panel.json")
    excluded = {r["problem_id"] for k in ("sources", "probes") for r in panel[k]}
    t = cfg["training"]
    limit = t["steps"] * t["batch_size"]
    rng = random.Random(t["seed"])
    # Exclude all source and probe problems, including reference questions.
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint(cfg, "qwen_math"), local_files_only=True
    )
    pools = []
    for db, glob, fields in (
        (GSM, "main/train-*.parquet", ("question", "answer")),
        (NUMINA, "data/train-*.parquet", ("problem", "solution")),
    ):
        pool, seen = [], set(excluded)
        for row in examples(*db, glob, fields):
            q, answer = (row[k] for k in fields)
            if not q or not answer:
                continue
            key = problem_key(q)
            if key in seen:
                continue
            prompt = f"Question: {q}\n\nSolution:\n"
            length = len(tokenizer.encode(prompt, add_special_tokens=False)) + len(
                tokenizer.encode(answer, add_special_tokens=False)
            )
            if length > 1024:
                continue
            seen.add(key)
            pool.append(
                dict(problem_id=key, prompt=prompt, response=answer, corpus=db[0])
            )
            if len(pool) >= limit:
                break
        pools.append(pool)
        excluded.update(seen)
    n = (limit + 1) // 2
    chosen = rng.sample(pools[0], n) + rng.sample(pools[1], limit - n)
    rng.shuffle(chosen)
    write_json(
        Path(cfg["output"]) / name / "training_panel.json",
        dict(
            rows=chosen,
            signature=digest(chosen),
            excluded_questions=len(
                {r["problem_id"] for k in ("sources", "probes") for r in panel[k]}
            ),
        ),
    )

def train(cfg, name):
    label = name.removeprefix("train-")
    options = cfg["training"]
    torch.manual_seed(options["seed"])
    root = Path(cfg["output"]) / "checkpoints" / label
    root.mkdir(exist_ok=True, parents=True)
    path = checkpoint(cfg, label)
    panel = read_json(Path(cfg["output"]) / "training-panel" / "training_panel.json")
    manifest = {
        **options,
        "model": label,
        "checkpoint": str(path),
        "data": panel["signature"],
        "optimizer": "AdamW",
        "loss": "token-mean supervised response CE, all model parameters",
        "precision": "BF16 autocast, FP32 parameters and AdamW moments",
    }
    if (root / "protocol.json").exists() and read_json(
        root / "protocol.json"
    ) != manifest:
        raise ValueError("The frozen SFT protocol changed")
    write_json(root / "protocol.json", manifest)
    if not (root / "step-0").exists():
        (root / "step-0").symlink_to(path.resolve(), target_is_directory=True)
    resume = root / "resume.pt"
    completed = (
        torch.load(resume, map_location="cpu", weights_only=True)
        if resume.exists()
        else None
    )
    start = int(completed["step"]) if completed else 0
    current = root / f"step-{start}"
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            current,
            dtype=torch.float32,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .to(cfg.get("device","cuda:0"))
        .train()
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    optim = torch.optim.AdamW(
        model.parameters(), lr=options["learning_rate"], foreach=False, fused=cfg.get("device","cuda:0").startswith("cuda")
    )
    if completed:
        optim.load_state_dict(completed["optimizer"])
        del completed
    rows = panel["rows"]
    bs = options["batch_size"]
    microbatch = options["microbatch_size"]
    if not 1 <= microbatch <= bs or options["checkpoint_every"] <= 0:
        raise ValueError("Invalid microbatch size or checkpoint interval")
    if len(rows) != bs * options["steps"]:
        raise ValueError("Training panel does not match the frozen schedule")
    log = root / "training.jsonl"
    for step in range(start, options["steps"]):
        tokens = []
        for row in rows[step * bs : (step + 1) * bs]:
            prefix = tok.encode(row["prompt"], add_special_tokens=False)
            gold = tok.encode(row["response"], add_special_tokens=False)
            if not prefix or not gold:
                raise ValueError("Empty supervision in the frozen SFT data")
            tokens.append((prefix, gold))
        total = sum(len(gold) for _, gold in tokens)
        optim.zero_grad(set_to_none=True)
        avg = 0.0
        for start_row in range(0, len(tokens), microbatch):
            pack = tokens[start_row : start_row + microbatch]
            x, mask, owners, positions, y = supervised_batch(pack, cfg.get("device","cuda:0"))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.get("device","cuda:0").startswith("cuda")):
                h = model.model(
                    input_ids=x, attention_mask=mask, use_cache=False
                ).last_hidden_state[owners, positions]
                logits = model.get_output_embeddings()(h)
                nll = (
                    torch.nn.functional.cross_entropy(
                        logits.float(), y, reduction="sum"
                    )
                    / total
                )
            if not bool(torch.isfinite(nll)):
                raise FloatingPointError(f"Nonfinite SFT loss at step {step + 1}")
            nll.backward()
            avg += float(nll.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        with log.open("a", encoding="utf-8") as stream:
            import json

            stream.write(json.dumps(dict(step=step + 1, tokens=total, loss=avg)) + "\n")
        if (step + 1) % options["checkpoint_every"] == 0 or step + 1 == options[
            "steps"
        ]:
            directory = root / f"step-{step + 1}"
            model.save_pretrained(directory)
            tok.save_pretrained(directory)
            tmp = root / ".resume.pt"
            torch.save(dict(step=step + 1, optimizer=optim.state_dict()), tmp)
            os.replace(tmp, resume)
            print(f"{label}: saved step {step + 1}", flush=True)
        elif (step + 1) % 10 == 0:
            print(f"{label}: step {step + 1}, loss {avg:.6f}", flush=True)
    write_json(root / "done.json", dict(steps=options["steps"]))

def supervised_batch(pack, device):
    """Only response targets enter the joint token-mean CE."""
    width = max(len(prefix) + len(gold) - 1 for prefix, gold in pack)
    x = torch.zeros((len(pack), width), dtype=torch.long)
    mask = torch.zeros_like(x)
    owners, positions, labels = [], [], []
    for i, (prefix, gold) in enumerate(pack):
        context = prefix + gold[:-1]
        x[i, : len(context)] = torch.tensor(context)
        mask[i, : len(context)] = 1
        owners.extend([i] * len(gold))
        positions.extend(range(len(prefix) - 1, len(context)))
        labels.extend(gold)
    return tuple(
        t.to(device)
        for t in (
            x,
            mask,
            torch.tensor(owners),
            torch.tensor(positions),
            torch.tensor(labels),
        )
    )

def stage_steps(cfg):
    opts = cfg["training"]
    return sorted({
        0,
        opts["steps"],
        *range(opts["checkpoint_every"], opts["steps"] + 1, opts["checkpoint_every"]),
    })


def temporal(cfg,model):
    from .analysis import array,profile_root,indices
    from .decomposition import cells
    from .predictors import ProfileRidge,score
    panel,_,_=load_panel(cfg,"aligned",model)
    train,test=[indices(panel,"sources",s) for s in ("train","test")]
    obs,tgt=[indices(panel,"probes",s) for s in ("A","B")]
    if model=="qwen_math":
        stages=[(s,Path(cfg["output"])/"checkpoints"/model/f"step-{s}") for s in stage_steps(cfg)]
    else:
        stages=[(int(s),checkpoint(cfg,m)) for s,m in cfg["olmo_stages"].items()]
        stages.sort()
    for step,path in stages:
        measure(cfg,"aligned",model,condition=f"step-{step}",stage=path)
    roots=[profile_root(cfg,"aligned",model,f"step-{s}") for s,_ in stages]
    mask=np.logical_and.reduce([np.load(r/"baseline_error_mass.npy")>=1e-5 for r in roots])
    rows=[]
    for part in ("total","rep","head"):
        for metric in ("log_odds","loss","error_normalized"):
            o,t=obs[mask[obs]],tgt[mask[tgt]]
            initial=array(cfg,"aligned",model,"natural",metric,part,"step-0")
            fit=ProfileRidge.fit(cells(initial,train,o))
            for step,_ in stages:
                cur=array(cfg,"aligned",model,"natural",metric,part,f"step-{step}")
                native=ProfileRidge.fit(cells(cur,train,o))
                for label,regressor,bank in (("frozen",fit,initial),("refit",native,cur)):
                    prediction=regressor.decode(regressor.encode(cells(cur,test,o)),cells(bank,train,t))
                    rows.append(dict(model=model,step=step,component=part,metric=metric,predictor=label,
                                     **score(cells(cur,test,t),prediction)))
    single=mask & np.logical_and.reduce([np.load(r/"single_token_spans.npy") for r in roots])
    o,t=obs[single[obs]],tgt[single[tgt]]
    for part in ("total","rep","head"):
        for metric in ("loss","error_normalized"):
            initial=array(cfg,"aligned",model,"natural",metric,part,"step-0")
            fit=ProfileRidge.fit(cells(initial,train,o))
            for (step,_),root in zip(stages,roots):
                cur=array(cfg,"aligned",model,"natural",metric,part,f"step-{step}")
                estimate=fit.decode(fit.encode(cells(cur,test,o)),cells(initial,train,t))
                if metric=="error_normalized":estimate*=np.load(root/"baseline_error_mass.npy")[t]
                truth=array(cfg,"aligned",model,"natural","loss",part,f"step-{step}")
                rows.append(dict(model=model,step=step,component=part,metric="loss_common_single_token",predictor="frozen_"+metric,
                                 **score(cells(truth,test,t),estimate)))
    write_csv(Path(cfg["output"])/"analysis"/"temporal"/model/"prediction.csv",rows)
