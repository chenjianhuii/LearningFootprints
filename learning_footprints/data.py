"""Build public-data response pools and sample new model rollouts."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from .common import checkpoint, read_json, write_json, digest
from .panels import problem_key

GSM = ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main")
NUMINA = ("AI-MO/NuminaMath-CoT", "9d8d210c9f6a36c8f3cd84045668c9b7800ef517", None)
AIME = ("MathArena/aime_2026", "d61f486805306e6e6b5913504c07763a99e1b112", None)
WIKI = ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3", "wikitext-2-raw-v1")
ALPACA = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/f13496211289def0ff88ae673389ae14a818b4b3/alpaca_data.json"
MBPP = "https://raw.githubusercontent.com/google-research/google-research/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/mbpp.jsonl"


def fetch_dataset(spec, split="train", *, offline=False):
    from datasets import load_dataset, DownloadConfig
    repo, revision, name = spec
    return load_dataset(repo, name, split=split, revision=revision,
                        download_config=DownloadConfig(local_files_only=offline))


def fetch_file(cfg, url):
    name = url.rsplit("/", 1)[-1]
    path = Path(cfg["output"]) / "downloads" / name
    if not path.exists():
        if cfg.get("offline"):
            raise FileNotFoundError(f"Offline public dataset missing: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    return path.read_text(encoding="utf-8")


def row(domain, problem, prompt, solution, **extra):
    return dict(domain=domain, problem_id=problem_key(problem), problem=problem,
                prompt=prompt, solution=solution, **extra)


def math_row(domain, problem, answer):
    return row(domain, problem, f"Question: {problem}\n\nSolution:\n", answer)


def shuffled(dataset, seed):
    rng = np.random.default_rng(seed)
    for i in rng.permutation(len(dataset)):
        yield dataset[int(i)]


def read_wiki(cfg):
    """Group complete WikiText articles; a title is the problem identifier."""
    import re
    articles = {}
    title = None
    for r in fetch_dataset(WIKI, offline=cfg.get("offline", False)):
        line = r["text"].strip()
        heading = re.fullmatch(r"=\s*([^=]+?)\s*=", line)
        if heading:
            title = heading[1].strip()
            articles.setdefault(title, [])
        elif title and line and not line.startswith("="):
            articles[title].append(line)
    return [(title, "\n\n".join(text)) for title, text in articles.items() if text]


def generate_rollouts(cfg, prompts, seed, *, min_new=10, max_new=512):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = checkpoint(cfg, "qwen_math")
    device = cfg.get("device", "cuda:0")
    tok = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
                                               local_files_only=True, attn_implementation="sdpa").to(device).eval()
    torch.manual_seed(seed)
    result = []
    size = cfg.get("generation_batch_size", 16)
    with torch.inference_mode():
        for i in range(0, len(prompts), size):
            block = prompts[i:i+size]
            batch = tok([r["prompt"] for r in block], padding=True, add_special_tokens=False,
                        return_tensors="pt").to(device)
            output = model.generate(**batch, min_new_tokens=min_new, max_new_tokens=max_new,
                                    do_sample=True, temperature=1., top_p=1., top_k=0,
                                    pad_token_id=tok.pad_token_id)
            for j, r in enumerate(block):
                ids = output[j, batch.input_ids.shape[1]:].tolist()
                if tok.eos_token_id in ids:
                    ids = ids[:ids.index(tok.eos_token_id)]
                if not ids:
                    raise ValueError("Empty rollout; rerun with a different sampling seed")
                prefix = batch.input_ids[j][batch.attention_mask[j].bool()].tolist()
                result.append({**r, "solution": tok.decode(ids, skip_special_tokens=True,
                              clean_up_tokenization_spaces=False), "native_ids": prefix+ids,
                              "native_start": len(prefix)})
            print(f"Generated {min(i+size,len(prompts))}/{len(prompts)} responses", flush=True)
    return result


def prepare_corpus(cfg):
    """Create a new pool. No precomputed experimental results are inputs."""
    out = Path(cfg["output"]) / "corpus.json"
    if out.exists():
        saved = read_json(out)
        if saved["settings"] != cfg["data"]:
            raise ValueError("Corpus settings changed; use a new output directory")
        return saved["rows"]
    d = cfg["data"]
    seed, n = d["seed"], d["pool_per_domain"]
    offline = cfg.get("offline", False)
    gsm = list(shuffled(fetch_dataset(GSM, offline=offline), seed))
    math_problems = gsm[:d["math_problems"]]
    math_rows = []
    for p in math_problems:
        for k in range(d["math_rollouts_per_problem"]):
            r = math_row("gsm8k_rollout", p["question"], "")
            r["prompt"] = "Question: " + p["question"] + "\nFinish with #### followed by the numeric answer.\n\nSolution:\n"
            math_rows.append({**r, "purpose": "math_discovery", "rollout": k})
    # Independent math-probe pool, also reusable for cross-domain reconstruction.
    math_probes = []
    for p in gsm[d["math_problems"]:d["math_problems"]+d["math_probe_problems"]]:
        math_probes.append({**math_row("gsm8k_reference", p["question"], p["answer"]),
                            "purpose": "math_probes"})
    # Reserve the primary math panel first; these problems cannot enter the other pools.
    blocked = {r["problem_id"] for r in math_rows + math_probes}
    remaining = [p for p in gsm if problem_key(p["question"]) not in blocked]
    easy_gen = [math_row("gsm8k_rollout", p["question"], "") for p in remaining[:n]]
    easy_ref = [math_row("gsm8k_reference", p["question"], p["answer"]) for p in remaining[n:2*n]]

    hard_reference, hard_generate = [], []
    numina = fetch_dataset(NUMINA, offline=offline)
    # Draw independent eligible problems from both main math and olympiad subsets.
    seen = set(blocked)
    subgroups = {"math": [], "olympiads": []}
    for p in shuffled(numina, seed+1):
        source = str(p.get("source", ""))
        if source not in subgroups or not p.get("problem") or not p.get("solution"):
            continue
        key = problem_key(p["problem"])
        if key in seen:
            continue
        seen.add(key)
        if len(subgroups[source]) < n*2:
            subgroups[source].append(p)
        if all(len(v) >= n*2 for v in subgroups.values()):
            break
    for source, group in subgroups.items():
        for p in group[:n//2]:
            hard_reference.append(math_row("hard_math_reference", p["problem"], p["solution"]))
        for p in group[n//2:n//2+n]:
            hard_generate.append(math_row("hard_math_rollout", p["problem"], ""))
        for p in group[n//2+n:]:
            math_probes.append({**math_row("hard_math_reference", p["problem"], p["solution"]),
                                "purpose": "math_probes"})
    # AIME is included in the sampled hard-math pool, not used as a reference answer.
    aime_split = d.get("aime_split", "train")
    aime = list(fetch_dataset(AIME, split=aime_split, offline=offline))
    aime_rows = [math_row("hard_math_rollout", p.get("problem") or p.get("question"), "")
                 for p in aime if p.get("problem") or p.get("question")]
    count_aime = min(30, len(aime_rows), n)
    hard_generate = aime_rows[:count_aime] + hard_generate[:n-count_aime]

    alpaca = json.loads(fetch_file(cfg, ALPACA))
    instructions = []
    import re
    for x in shuffled(alpaca, seed+2):
        q = x["instruction"] + ("\n" + x["input"] if x.get("input") else "")
        if re.search(r"\b(math|code|python|calculate|programming|equation)\b", q, re.I):
            continue
        instructions.append(row("instruction_sft", q, f"Instruction: {q}\n\nResponse:\n", x["output"]))
        if len(instructions) == n:
            break
    mbpp = [json.loads(s) for s in fetch_file(cfg, MBPP).splitlines() if s.strip()]
    code = [row("code_sft", x["text"], f"Question: {x['text']}\n\nSolution:\n", x["code"])
            for x in shuffled(mbpp, seed+3) if 601 <= x["task_id"] <= 974]
    code_extension = [row("code_sft", x["text"], f"Question: {x['text']}\n\nSolution:\n", x["code"],
                          purpose="native_extension") for x in mbpp if not 601 <= x["task_id"] <= 974]
    # WikiText uses native prefix/continuation windows instead of artificial prompts.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(checkpoint(cfg, "qwen_math"), local_files_only=True)
    wiki, rng = [], np.random.default_rng(seed+4)
    articles = read_wiki(cfg)
    for title, article in shuffled(articles, seed+4):
        ids = tok.encode(article, add_special_tokens=False, verbose=False)
        if len(ids) < 65:
            continue
        start = int(rng.integers(max(1, len(ids)-576+1)))
        ids = ids[start:start+576]
        wiki.append(row("pretraining_text", title, tok.decode(ids[:64]), tok.decode(ids[64:]),
                        native_ids=ids, native_start=64))
        if len(wiki) >= n:
            break

    rollout = generate_rollouts(cfg, easy_gen + hard_generate, d["rollout_seed"])
    math_rollout = generate_rollouts(cfg, math_rows, d["math_seed"], min_new=4)
    rows = rollout + easy_ref + hard_reference + instructions + code + code_extension + wiki + math_rollout + math_probes
    rows = [r for r in rows if r["solution"]]
    for i,r in enumerate(rows):
        r["context_id"] = f"{r['problem_id']}/{i}"
    write_json(out, dict(settings=d, signature=digest(rows), rows=rows))
    return rows
