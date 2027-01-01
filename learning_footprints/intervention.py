"""Unscreened WikiText training with fixed learning-unit directions."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from .common import checkpoint,read_json,write_json,write_csv,digest
from .data import read_wiki
from .panels import problem_key
from .parameter_space import ParameterUnits,vector_norm,dot,scale


PRIMARY=("numerical_space","comment_marker","digit5","digit3","quantity_question","addition")
NAMES=("length","volume","mass","cost","width","distance","voltage","duration","weight","capacity",
       "temperature","interest","height","radius","amount","span")
OBJECTS=("notebooks","glass jars","red markers","paper flags","rubber wheels","model boats",
         "blue tiles","brass keys","wooden frames","envelopes","metal rings","sketchbooks",
         "seed packets","plastic trays","felt badges","desk lamps")


def behavior_probes(tok,*,selection=False):
    examples=[]
    def add(group,prefix,target,competitor=None):
        ids=tok.encode(prefix,add_special_tokens=False)
        result=tok.encode(prefix+target,add_special_tokens=False)
        if result[:-1]!=ids or len(result)!=len(ids)+1: return
        alt=None
        if competitor is not None:
            other=tok.encode(prefix+competitor,add_special_tokens=False)
            if other[:-1]!=ids or len(other)!=len(ids)+1 or other[-1]==result[-1]: return
            alt=other[-1]
        examples.append(dict(group=group,prefix=prefix,ids=ids,target=target,target_id=result[-1],alternative_id=alt))
    for i,(name,obj) in enumerate(zip(NAMES,OBJECTS)):
        a,b=18+3*i,3+i%5
        if selection:
            a+=100;b+=20;name="test_"+name;obj="sample "+obj
        # An empty competitor is not appropriate for full-vocabulary log-odds.
        add("numerical_space",f"{name} = {a} +"," ")
        add("comment_marker",f"records = {a}\nlimit = {b}\n","#","filtered")
        add("math_space",f"Solution:\n{a} +"," ")
        add("prose_numerical_space",f"The value is {a} +"," ")
        add("prose_space",f"The {obj} were kept in the"," ")
        add("math_comment",f"{name} = {a} + {b}\n","#","total")
        add("markdown",f"The report on {name} follows.\n","##","The")
        add("hashtag",f"Write a hashtag for {obj}:\n","#","The")
        add("final_answer",f"The answer is {a+b}.\n","####","The")
        a,b=3+i+(100 if selection else 0),5+2*i
        p=f"Question: Choose a number between 1 and 9 for the {obj}.\n\nSolution: "
        add("digit5",p,"5");add("digit3",p,"3")
        add("quantity_question",f"Question: A supplier puts {b} {obj} in each of {a} boxes. Now ask"," how")
        add("addition",f"Question: Add the {a} and {b} {obj} from two deliveries.\n\nSolution:\n{a}"," +"," -")
    for p,t in (("The gardener placed the tools in the"," shed"),("After dinner they walked to the"," park"),
        ("The empty room felt quiet and"," peaceful"),("When the concert ended the audience"," applauded"),
        ("The report was delivered early in the"," morning"),("The visitor returned the book to the"," library"),
        ("The sails moved gently in the"," wind"),("The children waited quietly by the"," door")):
        add("ordinary_text",p,t)
    for group in PRIMARY:
        if sum(r["group"]==group for r in examples)<6:
            raise ValueError(f"Too few tokenizer-stable probes for {group}; revise public prompt templates")
    return examples


def prepare_batches(cfg,tok):
    """Sample 64-token prefixes + 256-token continuations independently of units."""
    opt=cfg["intervention"]
    panel_path=Path(cfg["output"])/"panels"/"domains"/"qwen_math"/"panel.json"
    if not panel_path.exists():
        raise FileNotFoundError("Prepare the seven-domain panel before drawing disjoint intervention text")
    used={r["problem_id"] for r in read_json(panel_path)["sources"] if r["domain"]=="pretraining_text"}
    articles=read_wiki(cfg)
    result={}
    for seed in opt["seeds"]:
        rng=np.random.default_rng(seed);slots=[]
        for i in rng.permutation(len(articles)):
            title,text=articles[i];key=problem_key(title)
            if key in used: continue
            ids=tok.encode(text,add_special_tokens=False,verbose=False)
            width=opt["prefix_tokens"]+opt["response_tokens"]
            if len(ids)<width: continue
            start=int(rng.integers(len(ids)-width+1))
            slots.append(dict(problem_id=key,ids=ids[start:start+width],position=opt["prefix_tokens"]))
            used.add(key)
            if len(slots)==opt["steps"]*opt["responses_per_batch"]:break
        if len(slots)!=opt["steps"]*opt["responses_per_batch"]:
            raise ValueError("Insufficient disjoint full WikiText windows")
        result[str(seed)]=slots
    return result


@torch.no_grad()
def evaluate(model,examples):
    out=[]
    device=model.get_input_embeddings().weight.device
    for row in examples:
        x=torch.tensor([row["ids"]],device=device)
        # Score the full updated model, not the local linear response.
        states=model.model(input_ids=x,use_cache=False).last_hidden_state[:,-1]
        head=model.get_output_embeddings()
        z=(states.double()@head.weight.double().T).flatten()
        if head.bias is not None: z+=head.bias.double()
        cap=getattr(model.config,"final_logit_softcapping",None)
        if cap:z=(z/cap).tanh()*cap
        y=row["target_id"];alt=row["alternative_id"]
        v=z[y]
        if alt is None:
            z=z.clone();z[y]=-torch.inf;v=v-z.logsumexp(0)
        else:v=v-z[alt]
        out.append(float(v))
    return np.array(out)


def select_units(cfg,eng,tokenizer):
    """Fresh ICA IDs: select an orientation using independent selection prompts.
    
    This optional deterministic selection is a replacement for the paper's
    qualitative unit selection, not an attempt to recover historical axis IDs.
    """
    opt=cfg["intervention"]
    manual=opt.get("units")
    rank=eng.units.axes.shape[1]
    if manual:
        choice={}
        for behavior in PRIMARY:
            entry=manual[behavior]
            unit,sign=int(entry["unit"]),int(entry["sign"])
            if not 1<=unit<=rank or sign not in (-1,1): raise ValueError("Invalid unit/sign")
            choice[behavior]=dict(unit=unit,sign=sign)
        if len({x["unit"] for x in choice.values()})!=len(PRIMARY):raise ValueError("Use distinct units")
        return choice
    # Compare directional derivatives on selection prompts, never evaluation
    # trajectories. The first-order proxy uses a small centered finite difference
    # on the frozen decoded directions for the behavior-specific score.
    selection=behavior_probes(tokenizer,selection=True)
    effects=[]
    for k in range(rank):
        a=np.zeros(rank);a[k]=1
        d=eng.decode(a)
        norm=vector_norm(d)
        step=cfg["radius"]/(norm+1e-30)*.05
        with torch.no_grad():
            for p,v in zip(eng.params,d,strict=True):p.add_(v,alpha=step)
        plus=evaluate(eng.model,selection)
        eng.reset()
        with torch.no_grad():
            for p,v in zip(eng.params,d,strict=True):p.add_(v,alpha=-step)
        minus=evaluate(eng.model,selection)
        eng.reset();del d
        # Use unit-norm parameter direction to compare axes without norm bias.
        delta=(plus-minus)/(.1*cfg["radius"])
        effects.append([float(delta[[r["group"]==b for r in selection]].mean()) for b in PRIMARY])
    from scipy.optimize import linear_sum_assignment
    matrix=np.array(effects)
    i,j=linear_sum_assignment(-np.abs(matrix))
    return {PRIMARY[b]:dict(unit=int(a)+1,sign=1 if matrix[a,b]>=0 else -1,
                            selection_effect=float(matrix[a,b])) for a,b in zip(i,j)}


def run(cfg,*,only_behavior=None):
    from transformers import AutoTokenizer
    eng=ParameterUnits(cfg)
    tok=AutoTokenizer.from_pretrained(checkpoint(cfg,"qwen_math"),local_files_only=True)
    opt=cfg["intervention"];rank=eng.units.axes.shape[1]
    out=Path(cfg["output"])/"analysis"/"intervention";out.mkdir(parents=True,exist_ok=True)
    if (out/"selection.json").exists():
        units=read_json(out/"selection.json")
    else:
        units=select_units(cfg,eng,tok);write_json(out/"selection.json",units)
    examples=behavior_probes(tok);batches=prepare_batches(cfg,tok)
    write_json(out/"evaluation_panel.json",examples);write_json(out/"training_batches.json",batches)
    protocol=dict(units=units,options=opt,data=digest(batches),probes=digest(examples),basis=eng.protocol["panel"])
    if (out/"protocol.json").exists() and read_json(out/"protocol.json")!=protocol:
        raise ValueError("Intervention protocol changed; use a fresh output directory")
    write_json(out/"protocol.json",protocol)
    for behavior,selection in units.items():
        if only_behavior and behavior!=only_behavior:continue
        k=selection["unit"]-1; sign=selection["sign"]
        a=np.zeros(rank);a[k]=sign
        decoder=eng.decode(a);encoder=scale(eng.encoder_direction(k),sign)
        norm=vector_norm(decoder)
        for seed in opt["seeds"]:
            random=[]
            for j in range(opt["random_directions"]):
                rng=np.random.default_rng([seed,k,j])
                a=np.zeros(rank);donors=[i-1 for i in opt["random_donor_units"] if i<=rank and i-1!=k]
                a[donors]=rng.standard_normal(len(donors))
                d=eng.decode(a)
                proj=dot(d,decoder)/(norm**2)
                d=[v-proj*w for v,w in zip(d,decoder,strict=True)]
                random.append(scale(d,norm/vector_norm(d)))
            for mult in opt["multipliers"]:
                path=out/behavior/f"seed-{seed}"/f"lr-{mult}"
                arms=["normal","amplify","ablate","signed_amplify","signed_ablate"]+[f"random_{j}" for j in range(len(random))]
                for arm in arms:
                    dest=path/f"{arm}.json"
                    if dest.exists():continue
                    eng.reset()
                    trajectory=[evaluate(eng.model,examples).tolist()];corrections=[]
                    slots=batches[str(seed)]
                    for t in range(opt["steps"]):
                        batch=slots[t*opt["responses_per_batch"]:(t+1)*opt["responses_per_batch"]]
                        enc={str(i):r["ids"] for i,r in enumerate(batch)}
                        rows=[dict(question_id=str(i),positions={"native":[r["position"],len(r["ids"])]}) for i,r in enumerate(batch)]
                        g=eng.gradient(rows,enc,"native",joint=True)
                        lr=cfg["sgd_lr"]*mult
                        coefficient=-lr*dot(encoder,g)
                        corr=0.
                        if arm!="normal":
                            corr=coefficient if arm.startswith("signed") else abs(coefficient)
                            if arm.endswith("ablate"):corr=-corr
                        with torch.no_grad():
                            for p,d,z in zip(eng.params,g,random[int(arm.split("_")[1])] if arm.startswith("random_") else decoder,strict=True):
                                p.add_(d,alpha=-lr)
                                if corr:p.add_(z,alpha=corr)
                        corrections.append(dict(coefficient=coefficient,correction_norm=abs(corr)*norm,sgd_norm=lr*vector_norm(g)))
                        del g
                        trajectory.append(evaluate(eng.model,examples).tolist())
                    write_json(dest,dict(arm=arm,trajectory=trajectory,corrections=corrections))
                    print(f"{behavior}, seed {seed}, {mult}x, {arm}",flush=True)
            del random
        del encoder,decoder
    summarize(cfg)


def summarize(cfg):
    out=Path(cfg["output"])/"analysis"/"intervention"
    probes=read_json(out/"evaluation_panel.json")
    rows=[];corrections=[]
    for normal in sorted(out.glob("*/seed-*/lr-*/normal.json")):
        behavior,seed,mult=normal.parts[-4:-1]
        base=np.asarray(read_json(normal)["trajectory"])
        for p in sorted(normal.parent.glob("*.json")):
            data=read_json(p);delta=(np.asarray(data["trajectory"])-base)*1000
            for group in sorted({r["group"] for r in probes}):
                cols=[r["group"]==group for r in probes]
                for t,x in enumerate(delta[:,cols].mean(1)):
                    rows.append(dict(unit_behavior=behavior,seed=int(seed[5:]),multiplier=int(mult[3:]),arm=data["arm"],
                                     behavior=group,step=t,difference_millinats=float(x)))
            for t,r in enumerate(data["corrections"]):
                corrections.append(dict(unit_behavior=behavior,seed=seed,multiplier=mult,arm=data["arm"],step=t+1,**r))
    write_csv(out/"trajectory_and_specificity.csv",rows)
    write_csv(out/"corrections.csv",corrections)
    write_csv(out/"step20_matrix.csv",[r for r in rows if r["step"]==cfg["intervention"]["steps"] and r["behavior"] in PRIMARY])
