"""Finite-step measurement primitives: native token logits and exact head-first split."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import math
import numpy as np
import torch
from torch.nn.functional import cross_entropy, softplus
from transformers import AutoModelForCausalLM
from .common import RADIUS, SGD_LR, checkpoint, digest, write_json, read_json

@torch.no_grad()
def head_margins(model, features, gold):
    """Compute raw gold-versus-rest log-odds in FP64, including native softcap."""
    head = model.get_output_embeddings()
    weight = head.weight
    device = weight.device
    weight64 = weight.double()
    gold = gold.to(device)
    cap = getattr(model.config, "final_logit_softcapping", None)
    scores = []
    for indices in range(0, len(gold), 128):
        x = features[indices : indices + 128].to(device, dtype=torch.float64)
        y = gold[indices : indices + 128]
        z = x @ weight64.T
        if head.bias is not None:
            z.add_(head.bias.double())
        if cap:
            z = (z / cap).tanh() * cap
        label = z.gather(1, y[:, None]).flatten()
        z.scatter_(1, y[:, None], -torch.inf)
        scores.append(label - z.logsumexp(dim=1))
    return torch.cat(scores).cpu()

def readout_delta(m0, m1, m2):
    """Head-first effects in the paper's two reported metrics plus normalized loss."""
    if m0.shape != m1.shape or m0.shape != m2.shape:
        raise ValueError("Misaligned baseline/fixed-hidden/updated readout")
    l0, l1, l2 = (softplus(-m) for m in (m0, m1, m2))
    result = {
        "loss": (l0 - l2, l1 - l2, l0 - l1),
        "log_odds": (m2 - m0, m2 - m1, m1 - m0),
    }
    mass = torch.sigmoid(-m0)
    result["error_normalized"] = tuple(
        (part / mass.clamp_min(1e-5)) for part in result["loss"]
    )
    return result

def span_map(panel, signature, encoded):
    grouped = defaultdict(list)
    for i, row in enumerate(panel["probes"]):
        start, stop = row["positions"][signature]
        grouped[row["question_id"]].extend((p, i) for p in range(start, stop))
    output = []
    for question, pairs in grouped.items():
        pairs.sort()
        if len(pairs) != len({p for p, _ in pairs}):
            raise ValueError(f"Overlapping spans in question {question}")
        output.append((encoded[question], pairs))
    return sorted(output, key=lambda row: len(row[0]))

def pack(rows, token_budget, device):
    batch = []
    for row in rows:
        if batch and (len(batch) + 1) * len(row[0]) > token_budget:
            yield tensor_batch(batch, device)
            batch = []
        batch.append(row)
    if batch:
        yield tensor_batch(batch, device)

def tensor_batch(rows, device):
    width = max(len(seq) for seq, _ in rows)
    x = torch.zeros(len(rows), width, dtype=torch.long)
    mask = torch.zeros_like(x)
    indices, positions, ids, owner = [], [], [], []
    for i, (seq, spans) in enumerate(rows):
        x[i, : len(seq)] = torch.tensor(seq)
        mask[i, : len(seq)] = 1
        for p, dst in spans:
            indices.append(i)
            positions.append(p - 1)
            ids.append(seq[p])
            owner.append(dst)
    return (
        x.to(device),
        mask.to(device),
        torch.tensor(indices),
        torch.tensor(positions),
        torch.tensor(ids),
        torch.tensor(owner),
    )

def model_input_device(model):
    return model.get_input_embeddings().weight.device

@torch.no_grad()
def features(model, batches):
    blocks = []
    for x, mask, rows, indexes, _, _ in batches:
        states = model.model(
            input_ids=x, attention_mask=mask, use_cache=False
        ).last_hidden_state
        blocks.append(states[rows.to(states.device), indexes.to(states.device)].cpu())
    return torch.cat(blocks)

def loss(model, rows):
    x, mask, idx, positions, gold, _ = rows
    states = model.model(
        input_ids=x, attention_mask=mask, use_cache=False
    ).last_hidden_state
    head = model.get_output_embeddings()
    selected = states[idx.to(states.device), positions.to(states.device)].to(
        head.weight.device
    )
    z = head(selected).float()
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap:
        z = (z / cap).tanh() * cap
    return cross_entropy(z, gold.to(z.device))

def snapshot(params):
    return [p.detach().to("cpu", copy=True) for p in params]

@torch.no_grad()
def restore(params, weights):
    for p, q in zip(params, weights, strict=True):
        p.copy_(q)

def gradient_norm(params):
    norms = [
        float(torch.linalg.vector_norm(p.grad.detach(), dtype=torch.float64))
        for p in params
        if p.grad is not None
    ]
    return math.sqrt(math.fsum(v * v for v in norms))

class AdamControl:
    """An actual CPU AdamW step restored to one common bias-corrected state per source."""

    def __init__(self, params, lr, decay):
        self.params = [
            torch.nn.Parameter(p.detach().to("cpu", copy=True)) for p in params
        ]
        self.optimizer = torch.optim.AdamW(
            self.params, lr=lr, weight_decay=decay, foreach=False
        )
        self.moments = None

    def step(self, params):
        for dest, src in zip(self.params, params, strict=True):
            dest.grad = src.grad.detach().cpu() if src.grad is not None else None
        self.optimizer.step()
        restore(params, self.params)
        self.optimizer.zero_grad(set_to_none=True)

    def freeze(self, lr):
        self.optimizer.param_groups[0]["lr"] = lr
        self.moments = [
            {key: value.clone() for key, value in self.optimizer.state[p].items()}
            for p in self.params
        ]

    @torch.no_grad()
    def rewind(self, weights):
        for p, w, state in zip(self.params, weights, self.moments, strict=True):
            p.copy_(w)
            for key, value in state.items():
                self.optimizer.state[p][key].copy_(value)

def fitted_optimizer(model, params, panel, encoded, signature, cfg):
    opts = cfg["adamw"]
    adam = AdamControl(params, opts["warmup_learning_rate"], opts["weight_decay"])
    train = [r for r in panel["sources"] if r["split"] == "train"]
    # Spread warmup across the training source domains without any test-source supervision.
    rng = np.random.default_rng(cfg.get("optimizer_seed", 20261214))
    chosen = rng.choice(len(train), size=(opts["warmup_steps"], 4), replace=False)
    for selection in chosen:
        model.zero_grad(set_to_none=True)
        rows = [source_row(train[i], signature, encoded) for i in selection]
        loss(model, tensor_batch(rows, model_input_device(model))).backward()
        adam.step(params)
    model.zero_grad(set_to_none=True)
    adam.freeze(opts["comparison_learning_rate"])
    return adam

def source_row(row, signature, encoded):
    start, stop = row["positions"][signature]
    if stop - start != 1:
        raise ValueError("A source must be exactly one native supervision token")
    return encoded[row["question_id"]][:stop], [(start, 0)]


def load_model(cfg, path, *, checkpointing=False):
    kwargs = dict(dtype=torch.float32, local_files_only=True, attn_implementation="eager")
    if cfg.get("model_sharded"):
        from accelerate import infer_auto_device_map  # check optional dependency
        kwargs["device_map"] = "balanced"
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    if not cfg.get("model_sharded"):
        model.to(cfg.get("device","cuda:0"))
    model.eval()
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        for layer in model.model.layers:
            layer.training=True
    return model


def parameter_norm(params):
    return math.sqrt(math.fsum(float(torch.linalg.vector_norm(p.detach(),dtype=torch.float64))**2 for p in params))


def update_radius(cfg, kind, model):
    if kind in ("scaling","mixed","basis_transfer"):
        return cfg["native"]["relative_radius"] * parameter_norm(model.parameters())
    return cfg["radius"]


def profile_path(cfg, kind, model, condition="base"):
    return Path(cfg["output"])/"measurements"/kind/model/condition


class ProfileStore:
    """Restartable per-row store. Only requested quantities are allocated."""
    def __init__(self, root, manifest, shape, keys):
        root.mkdir(parents=True,exist_ok=True)
        meta=root/"measurement.json"
        if meta.exists() and read_json(meta)!=manifest:
            raise ValueError(f"Measurement protocol changed at {root}")
        write_json(meta,manifest)
        self.committed=self.open(root/"committed.npy",(shape[0],),bool)
        self.norms=self.open(root/"gradient_norm.npy",(shape[0],),np.float64)
        self.arrays={}
        for key in keys:
            path=root/("_".join(key)+".npy")
            if not path.exists() and self.committed.any():
                raise ValueError(f"Missing committed array at {path}")
            self.arrays[key]=self.open(path,shape,np.float32)

    @staticmethod
    def open(path,shape,dtype):
        a=np.load(path,mmap_mode="r+") if path.exists() else np.lib.format.open_memmap(path,mode="w+",dtype=dtype,shape=shape)
        if a.shape!=shape or a.dtype!=np.dtype(dtype):
            raise ValueError(f"Shape/dtype mismatch: {path}")
        return a

    def commit(self,i,norm,data):
        if set(data)!=set(self.arrays) or any(not np.isfinite(v).all() for v in data.values()):
            raise ValueError("Incomplete or nonfinite profile")
        for key,v in data.items():
            self.arrays[key][i]=v
            self.arrays[key].flush()
        self.norms[i]=norm; self.norms.flush()
        self.committed[i]=True; self.committed.flush()


def read_profile(root,arm="equal_norm",metric="log_odds",part="rep"):
    if not np.load(root/"committed.npy").all():
        raise ValueError(f"Incomplete measurements in {root}")
    return np.load(root/f"{arm}_{metric}_{part}.npy",mmap_mode="r")


class ProbeReader:
    """Evaluate native readouts, then sum shared multi-token probe spans."""
    def __init__(self,model,panel,encoded,signature,budget=2048):
        self.model=model
        self.batches=list(pack(span_map(panel,signature,encoded),budget,model_input_device(model)))
        self.gold,self.owner=[torch.cat([b[k] for b in self.batches]) for k in (4,5)]
        self.h0=features(model,self.batches)
        self.m0=head_margins(model,self.h0,self.gold)
        self.count=len(panel["probes"])

    def aggregate(self,x):
        return torch.zeros(self.count,dtype=x.dtype).index_add_(0,self.owner,x).numpy()

    def read(self):
        h1=features(self.model,self.batches)
        m1=head_margins(self.model,self.h0,self.gold)
        m2=head_margins(self.model,h1,self.gold)
        return {metric:{part:self.aggregate(v) for part,v in zip(("total","rep","head"),values)}
                for metric,values in readout_delta(self.m0,m1,m2).items()}

    def mass(self):
        return torch.full((self.count,),torch.inf,dtype=torch.float64).scatter_reduce_(
            0,self.owner,torch.sigmoid(-self.m0),reduce="amin",include_self=True).numpy()


def measure(cfg,kind,model_id,*,condition="base",stage=None,row_range=None):
    from .panels import load_panel
    panel,encoded,signature=load_panel(cfg,kind,model_id)
    path=Path(stage) if stage else checkpoint(cfg,model_id)
    if stage:
        from transformers import AutoTokenizer
        from .panels import panel_path
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
        texts=read_json(panel_path(cfg,kind,model_id)/"contexts.json")
        for key,ids in encoded.items():
            actual=tok(texts[key],add_special_tokens=False,truncation=True,max_length=cfg["aligned"]["context_tokens"]).input_ids
            if actual!=ids:raise ValueError(f"Stage tokenizer changed at {key}")
    model=load_model(cfg,path,checkpointing=cfg.get("gradient_checkpointing",False))
    torch.set_float32_matmul_precision("highest")
    params=list(model.parameters())
    radius=update_radius(cfg,kind,model)
    lr=cfg["sgd_lr"]
    opts=cfg["measurement"]
    arms=["equal_norm","natural"] if kind=="aligned" else ["equal_norm"]
    metrics=["log_odds","loss","error_normalized"] if kind=="aligned" else ["log_odds"]
    parts=["rep"] if kind in ("math","domains","mixed","matched","basis_transfer") else ["rep","total","head"] if kind=="aligned" else ["rep","total"]
    if kind=="scaling":
        metrics=["log_odds","loss"]
    if condition=="norm_control":
        arms=["equal_norm","natural"]
    adam=None
    if condition=="optimizer":
        arms=["natural","adamw"]
        adam=fitted_optimizer(model,params,panel,encoded,signature,cfg)
    base=snapshot(params)
    sources=panel["sources"]
    root=profile_path(cfg,kind,model_id,condition)
    if row_range:
        lo,hi=row_range; sources=sources[lo:hi]
        root=root/"shards"/f"{lo}-{hi}"
    keys=[(a,m,p) for a in arms for m in metrics for p in parts]
    manifest=dict(model=model_id,checkpoint=path.name,model_spec=cfg["models"][model_id],panel=panel["signature"],
                  radius=radius,lr=lr,keys=[list(k) for k in keys],
                  source_ids=[r["id"] for r in sources],probe_ids=[r["id"] for r in panel["probes"]],
                  readout="finite_fp32_update_fp64_score",adamw=cfg["adamw"] if adam else None)
    store=ProfileStore(root,manifest,(len(sources),len(panel["probes"])),keys)
    if store.committed.all():
        return
    reader=ProbeReader(model,panel,encoded,signature,opts["token_budget"])
    np.save(root/"baseline_error_mass.npy",reader.mass())
    np.save(root/"single_token_spans.npy",torch.bincount(reader.owner,minlength=reader.count).numpy()==1)
    for i,r in enumerate(sources):
        if store.committed[i]:
            continue
        model.zero_grad(set_to_none=True)
        batch=tensor_batch([source_row(r,signature,encoded)],model_input_device(model))
        loss(model,batch).backward()
        norm=gradient_norm(params)
        if not math.isfinite(norm):
            raise FloatingPointError("Nonfinite source gradient")
        data={}
        for arm in arms:
            if arm=="adamw":
                adam.rewind(base); adam.step(params)
            else:
                rate=lr if arm=="natural" else radius/norm if norm else 0.
                with torch.no_grad():
                    for p in params:
                        if p.grad is not None:
                            p.add_(p.grad,alpha=-rate)
            try:
                result=reader.read()
                for metric in metrics:
                    for part in parts:
                        data[arm,metric,part]=result[metric][part]
            finally:
                restore(params,base)
        store.commit(i,norm,data)
        if i==0 or (i+1)%25==0:
            print(f"{kind}/{model_id}/{condition}: {i+1}/{len(sources)}",flush=True)
    write_json(root/"done.json",dict(rows=len(sources),probes=len(panel["probes"])))


def assemble(cfg,kind,model,condition):
    """Combine independent row shards without loading the full matrix in RAM."""
    from .panels import load_panel
    panel,_,_=load_panel(cfg,kind,model)
    root=profile_path(cfg,kind,model,condition)
    shards=sorted((root/"shards").glob("*"),key=lambda p:int(p.name.split("-")[0]))
    if not shards:
        raise FileNotFoundError("No row shards")
    manifests=[read_json(p/"measurement.json") for p in shards]
    first=manifests[0]
    keys=[tuple(k) for k in first["keys"]]
    n,m=len(panel["sources"]),len(panel["probes"])
    ids=[i for meta in manifests for i in meta["source_ids"]]
    if ids!=list(range(n)):
        raise ValueError("Shards must cover every source exactly once, in order")
    meta={**first,"source_ids":ids}
    store=ProfileStore(root,meta,(n,m),keys)
    for p,local in zip(shards,manifests):
        if any(local[k]!=first[k] for k in first if k!="source_ids") or not np.load(p/"committed.npy").all():
            raise ValueError(f"Inconsistent or incomplete shard {p}")
        lo,hi=local["source_ids"][0],local["source_ids"][-1]+1
        for key,array in store.arrays.items():
            array[lo:hi]=np.load(p/("_".join(key)+".npy"),mmap_mode="r")
            array.flush()
        store.norms[lo:hi]=np.load(p/"gradient_norm.npy")
        store.norms.flush()
        store.committed[lo:hi]=True;store.committed.flush()
        for name in ("baseline_error_mass.npy","single_token_spans.npy"):
            if (root/name).exists():
                np.testing.assert_array_equal(np.load(root/name),np.load(p/name))
            else:
                np.save(root/name,np.load(p/name))
    write_json(root/"done.json",dict(rows=n,probes=m))
