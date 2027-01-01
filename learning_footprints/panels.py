"""Problem-disjoint aligned and native token panels."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import hashlib
import re
import unicodedata
import numpy as np
from .common import DOMAINS, MissingInput, SEED, assert_disjoint, digest, read_json, write_json

def problem_key(text: str) -> str:
    chars = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())
    return hashlib.sha256(chars.encode()).hexdigest()

def budget(total: int, domain_index: int) -> int:
    return total // len(DOMAINS) + (domain_index < total % len(DOMAINS))

def align(row, tokenizers, max_tokens, *, source):
    prefix = row["prompt"]
    text = prefix + row["solution"]
    encoded, boundaries = {}, {}
    for key, tokenizer in tokenizers.items():
        batch = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_tokens,
        )
        ids, offsets = batch.input_ids, batch.offset_mapping
        if len(ids) < 2:
            return None
        encoded[key] = ids
        # Require abutting whole native tokens and common text boundaries.
        selected = {
            left_end: i + 1
            for i, ((left, left_end), (right, right_end)) in enumerate(
                zip(offsets, offsets[1:])
            )
            if left < left_end == right < right_end and right >= len(prefix)
        }
        if offsets[-1][1] == len(text) and offsets[-1][0] < len(text):
            selected[len(text)] = len(ids)
        boundaries[key] = selected
    shared = sorted(set.intersection(*(set(b) for b in boundaries.values())))
    spans = []
    for start, stop in zip(shared, shared[1:]):
        positions = {k: [v[start], v[stop]] for k, v in boundaries.items()}
        lengths = [b - a for a, b in positions.values()]
        if any(a < 1 for a, _ in positions.values()):
            continue
        if (source and all(n == 1 for n in lengths)) or (
            not source and all(1 <= n <= 8 for n in lengths)
        ):
            spans.append(
                dict(start=start, end=stop, text=text[start:stop], positions=positions)
            )
    return (encoded, spans) if spans else None

@dataclass
class AlignedQuestion:
    problem_id: str
    context_id: str
    ids: dict
    spans: list
    text: str

def sample(rows, tokenizers, cap, rng, *, source, used, max_per_problem):
    if not rows:
        raise MissingInput("No eligible questions for the aligned text panel")
    groups = []
    pending = set(used)
    for row in rows:
        key = problem_key(row["problem"])
        if key in pending:
            continue
        data = align(row, tokenizers, cap, source=source)
        if data is None:
            continue
        ids, spans = data
        chosen = rng.permutation(len(spans))[:max_per_problem]
        context = f"{key}/{digest((row['prompt'], row['solution']))}"
        groups.append(
            AlignedQuestion(
                key,
                context,
                ids,
                [spans[i] for i in chosen],
                row["prompt"] + row["solution"],
            )
        )
        pending.add(key)
    return groups

def append(records, encoded, contexts, groups, quota, domain, split):
    used = set()
    remaining = quota
    # Round-robin by index within the per-question queues.
    for i in range(max((len(g.spans) for g in groups), default=0)):
        for group in groups:
            if i >= len(group.spans):
                continue
            records.append(
                dict(
                    id=len(records),
                    question_id=group.context_id,
                    problem_id=group.problem_id,
                    domain=domain,
                    split=split,
                    **group.spans[i],
                )
            )
            for tokenizer, tokens in group.ids.items():
                encoded[tokenizer][group.context_id] = tokens
            contexts[group.context_id] = group.text
            used.add(group.problem_id)
            remaining -= 1
            if not remaining:
                return used
    raise MissingInput(
        f"Only {quota - remaining}/{quota} compatible spans for {domain}/{split}"
    )


def _tokens(row, tokenizer, cap, *, preserve_native=False):
    """Native positions are supervised response tokens, never prompt tokens."""
    if preserve_native and "native_ids" in row:
        return row["native_ids"][:cap], row["native_start"]
    text = row["prompt"] + row["solution"]
    batch = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                      truncation=True, max_length=cap)
    start = next((i for i, (a,b) in enumerate(batch.offset_mapping)
                  if a >= len(row["prompt"]) and b > a), len(batch.input_ids))
    return batch.input_ids, max(start, 1)


def _partition(rows, fractions, seed):
    """Assign problem groups once, across domains and all responses."""
    keys = sorted({r["problem_id"] for r in rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    cut = np.cumsum([0] + [int(len(keys)*f) for f in fractions[:-1]] + [0])
    cut[-1] = len(keys)
    groups=[set(keys[a:b]) for a,b in zip(cut[:-1],cut[1:])]
    return [[r for r in rows if r["problem_id"] in group] for group in groups]


def _native_candidates(rows, tokenizer, cap, seed, preserve_native):
    rng = np.random.default_rng(seed)
    all_rows, encoded, contexts = [], {}, {}
    for r in rows:
        ids, start = _tokens(r, tokenizer, cap, preserve_native=preserve_native)
        context = r["context_id"]
        encoded[context] = ids
        contexts[context] = r["prompt"] + r["solution"]
        positions = np.arange(start, len(ids))
        rng.shuffle(positions)
        for p in positions:
            all_rows.append(dict(question_id=context, problem_id=r["problem_id"],
                domain=r["domain"], positions={"native":[int(p),int(p)+1]},
                text=tokenizer.decode([ids[p]])))
    rng.shuffle(all_rows)
    return all_rows, encoded, contexts


def _choose(records, count, seed, *, strict=True):
    if count is None:
        return records
    if strict and len(records) < count:
        raise MissingInput(f"Only {len(records)} eligible positions for requested {count}; expand the public data pool or reduce the budget.")
    rng = np.random.default_rng(seed)
    return [records[i] for i in rng.permutation(len(records))[:count]]


def save_panel(root, sources, probes, encodings, contexts, metadata):
    root.mkdir(parents=True, exist_ok=True)
    for group in (sources, probes):
        for i,r in enumerate(group):
            r["id"] = i
    panel = dict(sources=sources, probes=probes, **metadata)
    panel["signature"] = digest(panel)
    if (root/"panel.json").exists() and read_json(root/"panel.json") != panel:
        raise ValueError(f"Panel changed at {root}; use a different run directory")
    for key,tokens in encodings.items():
        write_json(root/f"encoding_{key}.json",tokens)
    write_json(root/"contexts.json",contexts)
    write_json(root/"panel.json",panel)
    return panel


def prepare_aligned(cfg, rows):
    from transformers import AutoTokenizer
    from .common import checkpoint
    root = Path(cfg["output"])/"panels"/"aligned"
    models = cfg["aligned"]["models"]
    if (root/"panel.json").exists():
        return read_json(root/"panel.json")
    tokenizers = {m:AutoTokenizer.from_pretrained(checkpoint(cfg,m),local_files_only=True,use_fast=True) for m in models}
    pool = [r for r in rows if not r.get("purpose")]
    rng = np.random.default_rng(cfg["seed"])
    # Stratify whole-problem partitions by domain. The corpus builder assigns
    # disjoint rollout/reference problems, so no key can cross partitions.
    groups = {s:[] for s in ("train","test","A","B")}
    checks = defaultdict(set)
    for domain in DOMAINS:
        p = [r for r in pool if r["domain"]==domain]
        parts = _partition(p,[.40,.10,.33,.17],cfg["seed"])
        for split, part in zip(groups,parts):
            groups[split].extend(part)
            checks[split].update(r["problem_id"] for r in part)
    assert_disjoint(**checks)
    sources,probes,encoded,contexts=[],[],{m:{} for m in models},{}
    opt=cfg["aligned"]
    for i,d in enumerate(DOMAINS):
        for split, is_source, quota in (
            ("train",True,opt["source_train_per_domain"]),("test",True,opt["source_test_per_domain"]),
            ("A",False,budget(opt["observed_spans"],i)),("B",False,budget(opt["target_spans"],i))):
            rows_d=[r for r in groups[split] if r["domain"]==d]
            rng.shuffle(rows_d)
            candidates=sample(rows_d,tokenizers,opt["context_tokens"],rng,
                              source=is_source,used=set(),max_per_problem=48 if is_source else 128)
            append(sources if is_source else probes,encoded,contexts,candidates,quota,d,split)
    return save_panel(root,sources,probes,encoded,contexts,dict(tokenizers={m:m for m in models},kind="aligned"))


def prepare_native(cfg, rows, kind, model):
    from transformers import AutoTokenizer
    from .common import checkpoint
    root=Path(cfg["output"])/"panels"/kind/model
    if (root/"panel.json").exists():
        return read_json(root/"panel.json")
    tokenizer=AutoTokenizer.from_pretrained(checkpoint(cfg,model),local_files_only=True,use_fast=True)
    seed=cfg["seed"]
    cap=cfg["native"]["context_tokens"]
    native=model=="qwen_math"
    sources,probes,encoding,contexts=[],[],{},{}
    def add(group, records, split, count=None, strict=True):
        r,e,c=_native_candidates(records,tokenizer,cap,seed+len(group),native)
        chosen=_choose(r,count,seed+len(group),strict=strict)
        group.extend({**x,"split":split} for x in chosen)
        # Preserve only contexts used by selected positions.
        used={x["question_id"] for x in chosen}
        encoding.update({k:v for k,v in e.items() if k in used})
        contexts.update({k:v for k,v in c.items() if k in used})
    if kind=="math":
        opt=cfg["math"]
        pool=[r for r in rows if r.get("purpose")=="math_discovery"]
        parts=_partition(pool,[.75,.125,.125],opt["split_seed"])
        for label, part in zip(("discovery","validation","test"),parts):
            add(sources,part,label)
        # Keep all native tokens from the fresh 192 solutions; actual source
        # count is recorded, not padded or truncated to the historical count.
        p=[r for r in rows if r.get("purpose")=="math_probes"]
        groups=_partition(p,[.2,.8],opt["split_seed"])
        for label,part,count in zip(("A","B"),groups,[opt["observed"]+opt["strict_probes"],opt["targets"]]):
            add(probes,part,label,count)
    elif kind=="domains":
        # Frozen math directions and domain-specific fits use identical probes.
        math_root=Path(cfg["output"])/"panels"/"math"/model
        math=read_json(math_root/"panel.json")
        probes=[dict(r) for r in math["probes"]]
        encoding.update(read_json(math_root/"encoding_native.json"))
        contexts.update(read_json(math_root/"contexts.json"))
        for i,d in enumerate(DOMAINS):
            opt=cfg["domains"]
            pool=[r for r in rows if not r.get("purpose") and r["domain"]==d]
            rng=np.random.default_rng(seed+i);rng.shuffle(pool)
            used=set()
            count=0
            for r in pool:
                if r["problem_id"] in used:continue
                ids,start=_tokens(r,tokenizer,cap,preserve_native=native)
                if len(ids)-start<10:continue
                split="train" if count*10<opt["train_per_domain"] else "test"
                positions=rng.choice(np.arange(start,len(ids)),10,replace=False)
                context=r["context_id"];encoding[context]=ids
                contexts[context]=r["prompt"]+r["solution"]
                sources.extend(dict(question_id=context,problem_id=r["problem_id"],domain=d,
                                     positions={"native":[int(p),int(p)+1]},text=tokenizer.decode([ids[p]]),
                                     split=split) for p in positions)
                used.add(r["problem_id"]);count+=1
                if count*10==opt["train_per_domain"]+opt["test_per_domain"]:break
            if count*10!=opt["train_per_domain"]+opt["test_per_domain"]:
                raise MissingInput(f"Insufficient independent responses for {d}")
    elif kind=="scaling":
        opt=cfg[kind]
        # Allocate complete problems to each fold, observation pool and target
        # increment; only the marginal response is truncated to the quota.
        folds=opt.get("fold_sizes",[opt["sources"]//4]*3+[opt["sources"]-3*(opt["sources"]//4)])
        tiers=opt.get("target_budgets",[opt["targets"]])
        for i,d in enumerate(DOMAINS):
            pool=[r for r in rows if r.get("purpose") in (None,"native_extension") and r["domain"]==d]
            rng=np.random.default_rng(seed+i)
            rng.shuffle(pool)
            cursor=0
            occupied=set()
            for role,split,count,tier in (
                *[(sources,str(f),budget(n,(i-f)%len(DOMAINS)),0) for f,n in enumerate(folds)],
                (probes,"A",budget(opt["observed"],i),0),
                *[(probes,"B",budget(t-(tiers[j-1] if j else 0),(i-j)%len(DOMAINS)),j+1) for j,t in enumerate(tiers)]):
                remaining=count
                while remaining:
                    if cursor==len(pool):
                        raise MissingInput(f"Insufficient {d} public response positions for {kind}/{split}: need {remaining} more.")
                    r=pool[cursor]; cursor+=1
                    if r["problem_id"] in occupied:
                        continue
                    ids,start=_tokens(r,tokenizer,cap,preserve_native=native)
                    if len(ids)-start<10:
                        continue
                    use=min(remaining,len(ids)-start)
                    context=r["context_id"]; occupied.add(r["problem_id"])
                    encoding[context]=ids[:start+use]
                    contexts[context]=r["prompt"]+r["solution"]
                    for p in range(start,start+use):
                        role.append(dict(question_id=context,problem_id=r["problem_id"],domain=d,
                                         positions={"native":[p,p+1]},text=tokenizer.decode([ids[p]]),
                                         split=split,tier=tier))
                    remaining-=use
    else:
        raise ValueError(f"Unknown panel {kind}")
        probes.sort(key=lambda r:r["tier"])
    # Source/probe partitions must not share a problem. All folds are disjoint.
    checks=defaultdict(set)
    for group, prefix in ((sources,"source"),(probes,"probe")):
        for r in group:
            checks[prefix+r["split"]].add(r["problem_id"])
    assert_disjoint(**checks)
    used={r["question_id"] for r in sources+probes}
    return save_panel(root,sources,probes,{"native":{k:v for k,v in encoding.items() if k in used}},
                      {k:v for k,v in contexts.items() if k in used},dict(tokenizers={model:"native"},kind=kind,model=model))


def panel_path(cfg, kind, model):
    root=Path(cfg["output"])/"panels"/kind
    return root if kind in ("aligned","matched") else root/model


def load_panel(cfg, kind, model):
    root=panel_path(cfg,kind,model)
    panel=read_json(root/"panel.json")
    signature=panel["tokenizers"][model]
    return panel,read_json(root/f"encoding_{signature}.json"),signature


def prepare_matched(cfg,rows):
    """The 7,000-source comparison uses a single two-tokenizer aligned panel."""
    from transformers import AutoTokenizer
    from .common import checkpoint
    root=Path(cfg["output"])/"panels"/"matched"
    if (root/"panel.json").exists():return read_json(root/"panel.json")
    models=cfg["matched"]["models"]
    tok={m:AutoTokenizer.from_pretrained(checkpoint(cfg,m),local_files_only=True,use_fast=True) for m in models}
    rng=np.random.default_rng(cfg["seed"]);sources=[];probes=[];encoded={m:{} for m in models};contexts={}
    for d in DOMAINS:
        pool=[r for r in rows if not r.get("purpose") and r["domain"]==d]
        parts=_partition(pool,[.64,.16,.20],cfg["seed"])
        for split,p,n in zip(("discovery","validation","test"),parts,cfg["matched"]["source_per_domain"]):
            rng.shuffle(p)
            candidates=sample(p,tok,cfg["native"]["context_tokens"],rng,source=True,used=set(),max_per_problem=48)
            append(sources,encoded,contexts,candidates,n,d,split)
    potential=[r for r in rows if r.get("purpose")=="math_probes"]
    a,b=_partition(potential,[.2,.8],cfg["seed"])
    for split,part,n in zip(("A","B"),(a,b),(cfg["matched"]["observed"],cfg["matched"]["targets"])):
        candidates=sample(part,tok,cfg["native"]["context_tokens"],rng,source=False,used=set(),max_per_problem=512)
        # Actual per-probe domain is not used in this matched decomposition.
        append(probes,encoded,contexts,candidates,n,"math",split)
    checks=defaultdict(set)
    for s in sources+probes: checks[s["split"]].add(s["problem_id"])
    assert_disjoint(**checks)
    return save_panel(root,sources,probes,encoded,contexts,dict(tokenizers={m:m for m in models},kind="matched"))
