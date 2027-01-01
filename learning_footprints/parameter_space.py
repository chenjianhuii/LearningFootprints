"""Parameter encoder E=H^+ J and decoder D=UC without storing U or D."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from .common import checkpoint,write_json,write_csv,read_json
from .measurement import (load_model,loss,source_row,tensor_batch,pack,span_map,
    model_input_device,snapshot,restore,gradient_norm,parameter_norm,ProbeReader)
from .panels import load_panel
from .analysis import profile_root,indices
from .decomposition import Units
from .predictors import score


def vector_norm(direction):
    return float(np.sqrt(sum(float(torch.linalg.vector_norm(x,dtype=torch.float64))**2 for x in direction)))


def dot(left,right):
    return sum(float((x.double()*y.double()).sum()) for x,y in zip(left,right,strict=True))


def scale(direction,a):
    return [x*a for x in direction]


def weighted_loss(model,batch,weights,*,metric="loss",fixed_head=False):
    x,mask,rows,pos,gold,owner=batch
    states=model.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
    head=model.get_output_embeddings()
    selected=states[rows.to(states.device),pos.to(states.device)].to(head.weight.device)
    if fixed_head:
        z=torch.nn.functional.linear(selected.double(),head.weight.detach().double(),
                                     None if head.bias is None else head.bias.detach().double())
    else:
        z=head(selected).float()
    cap=getattr(model.config,"final_logit_softcapping",None)
    if cap: z=(z/cap).tanh()*cap
    y=gold.to(z.device)
    if metric=="loss":
        values=cross_entropy(z,y,reduction="none")
    else:
        v=z.gather(1,y[:,None]).flatten()
        mask=torch.arange(z.shape[1],device=z.device)[None,:]==y[:,None]
        values=v-z.masked_fill(mask,-torch.inf).logsumexp(1)
    w=torch.as_tensor(weights,device=z.device,dtype=values.dtype)
    return (values*w[owner.to(z.device)]).sum()


class ParameterUnits:
    def __init__(self,cfg):
        self.cfg=cfg;self.model=load_model(cfg,checkpoint(cfg,"qwen_math"))
        self.params=list(self.model.parameters()); self.base=snapshot(self.params)
        self.panel,self.encoded,self.signature=load_panel(cfg,"math","qwen_math")
        root=Path(cfg["output"])/"analysis"/"units"/"math"/"qwen_math"/"base"/"equal_norm"
        self.units=Units.load(root/"basis.npz")
        self.protocol=read_json(root/"protocol.json")
        if self.protocol["panel"]!=self.panel["signature"]: raise ValueError("Basis/panel mismatch")
        self.norms=np.load(profile_root(cfg,"math","qwen_math")/"gradient_norm.npy")
        self.ref=[self.panel["sources"][i] for i in self.units.reference_ids]
        self.dual=np.linalg.solve(self.units.axes.T@self.units.axes,self.units.axes.T)
        self.device=model_input_device(self.model)
        self.token_budget=cfg["measurement"]["token_budget"]
        self.reader=ProbeReader(self.model,self.panel,self.encoded,self.signature,self.token_budget)
        self._param_index={id(p):i for i,p in enumerate(self.params)}
        self.body_params={n:p for n,p in self.model.model.named_parameters()}
        self.head=self.model.get_output_embeddings()

    def reset(self):
        restore(self.params,self.base);self.model.zero_grad(set_to_none=True)

    def gradient(self,rows,encoded,signature,*,joint=False):
        """A single joint token-mean CE gradient, evaluated at current weights."""
        self.model.zero_grad(set_to_none=True)
        items=[]
        for r in rows:
            if joint:
                seq=encoded[r["question_id"]]
                a,b=r["positions"][signature]
                items.append((seq[:b],[(p,0) for p in range(a,b)]))
            else:
                items.append(source_row(r,signature,encoded))
        total=sum(len(x[1]) for x in items)
        for batch in pack(items,self.token_budget,self.device):
            (loss(self.model,batch)*len(batch[4])/total).backward()
        return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in self.params]

    def decode(self,a):
        """Compute D a in one weighted backward pass over reference tokens."""
        self.reset()
        weights=self.units.coefficients@np.asarray(a)
        rates=-self.cfg["radius"]/self.norms[self.units.reference_ids]
        weights=weights*rates
        if not np.isfinite(weights).all(): raise ValueError("Invalid reference gradient norm")
        rows=[]
        for i,r in enumerate(self.ref):
            seq,positions=source_row(r,self.signature,self.encoded)
            rows.append((seq,[(positions[0][0],i)]))
        for b in pack(sorted(rows,key=lambda x:len(x[0])),self.token_budget,self.device):
            weighted_loss(self.model,b,weights).backward()
        return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in self.params]

    def encoder_direction(self,k):
        """One VJP: J^T q_k. Readout head is frozen in this derivative."""
        self.reset()
        # Exclude non-fit probes to avoid unnecessary backward passes.
        panel={**self.panel,"probes":[self.panel["probes"][i] for i in self.units.targets]}
        for b in pack(span_map(panel,self.signature,self.encoded),self.token_budget,self.device):
            weighted_loss(self.model,b,self.dual[k],metric="log_odds",fixed_head=True).backward()
        return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def jvp(self,direction,panel=None,encoded=None,signature=None,*,metric="log_odds",fixed_head=True,vocabulary=False):
        """Forward-mode body JVP, with optional direct readout tangent."""
        from torch.func import functional_call,jvp
        self.reset()
        panel=self.panel if panel is None else panel
        encoded=self.encoded if encoded is None else encoded
        signature=self.signature if signature is None else signature
        names=list(self.body_params)
        base=tuple(self.body_params[n].detach() for n in names)
        tangent=tuple(direction[self._param_index[id(self.body_params[n])]] for n in names)
        head=self.head
        w=head.weight.detach()
        dw=torch.zeros_like(w) if fixed_head else direction[self._param_index[id(head.weight)]]
        bias=head.bias.detach() if head.bias is not None else None
        db=(torch.zeros_like(bias) if fixed_head else direction[self._param_index[id(head.bias)]]) if bias is not None else None
        cap=getattr(self.model.config,"final_logit_softcapping",None)
        result=np.zeros(len(panel["probes"]),dtype=np.float64)
        vocabulary_rows=[]
        for batch in pack(span_map(panel,signature,encoded),self.token_budget,self.device):
            x,mask,rows,pos,gold,owner=batch
            def forward(ps):
                h=functional_call(self.model.model,dict(zip(names,ps)),(),dict(input_ids=x,attention_mask=mask,use_cache=False)).last_hidden_state
                return h[rows.to(h.device),pos.to(h.device)]
            h,dh=jvp(forward,(base,),(tangent,))
            # Score only the requested token logits; no full sequence-vocabulary tensor.
            for i in range(0,len(gold),128):
                a=h[i:i+128].to(w.device).double(); da=dh[i:i+128].to(w.device).double()
                y=gold[i:i+128].to(w.device)
                z=a@w.double().T; dz=da@w.double().T
                if not fixed_head: dz+=a@dw.double().T
                if bias is not None: z+=bias.double();dz+=db.double()
                if cap:
                    t=(z/cap).tanh(); z=t*cap;dz=dz*(1-t.square())
                gold_tangent=dz.gather(1,y[:,None]).flatten()
                if metric=="loss":
                    values=(z.softmax(1)*dz).sum(1)-gold_tangent
                else:
                    valid=torch.arange(z.shape[1],device=w.device)[None,:]!=y[:,None]
                    probabilities=z.masked_fill(~valid,-torch.inf).softmax(1)
                    values=gold_tangent-(probabilities*dz).sum(1)
                np.add.at(result,owner[i:i+128].numpy(),values.cpu().numpy())
                if vocabulary:
                    logprob_tangent=dz-(z.softmax(1)*dz).sum(1,keepdim=True)
                    for j,o in enumerate(owner[i:i+128].tolist()):
                        hi=logprob_tangent[j].topk(5);lo=(-logprob_tangent[j]).topk(5)
                        vocabulary_rows.append(dict(owner=o,positive=[dict(token_id=int(k),effect=float(v)) for k,v in zip(hi.indices,hi.values)],
                            negative=[dict(token_id=int(k),effect=-float(v)) for k,v in zip(lo.indices,lo.values)]))
        return (result,vocabulary_rows) if vocabulary else result

    def encode(self,u):
        return self.dual@self.jvp(u)[self.units.targets]

    @torch.no_grad()
    def finite(self,u):
        self.reset()
        try:
            for p,d in zip(self.params,u,strict=True): p.add_(d)
            return self.reader.read()["log_odds"]["rep"]
        finally:
            self.reset()


def decoder_evaluation(cfg):
    """Table 2: actual writes and matched first-order controls."""
    from .common import DOMAINS
    eng=ParameterUnits(cfg)
    panel,encoded,sig=load_panel(cfg,"domains","qwen_math")
    rng=np.random.default_rng(cfg["seed"])
    from transformers import AutoTokenizer
    from .panels import _tokens
    tok=AutoTokenizer.from_pretrained(checkpoint(cfg,"qwen_math"),local_files_only=True,use_fast=True)
    by_context={v["context_id"]:v for v in read_json(Path(cfg["output"])/"corpus.json")["rows"]}
    cases=[]
    for domain in DOMAINS:
        pool=[r for r in panel["sources"] if r["split"]=="test" and r["domain"]==domain]
        groups={}
        for r in pool: groups.setdefault(r["problem_id"],[]).append(r)
        keys=list(groups);rng.shuffle(keys)
        if len(keys)<8:
            raise ValueError(f"Need eight disjoint held-out problems in {domain} for Table 2")
        chosen=[groups[k][int(rng.integers(len(groups[k])))] for k in keys[:8]]
        cases.extend((domain,"single_token",[r]) for r in chosen[:4])
        for i in (4,6):
            batch=[]
            for r in chosen[i:i+2]:
                # Use all response positions from the corresponding corpus record.
                ids,start=_tokens(by_context[r["question_id"]],tok,cfg["native"]["context_tokens"],preserve_native=True)
                encoded[r["question_id"]]=ids
                batch.append({**r,"positions":{sig:[start,len(ids)]}})
            cases.append((domain,"joint_batch",batch))
    rows=[]; strict=np.setdiff1d(np.arange(len(eng.panel["probes"])),np.r_[eng.units.targets,eng.protocol["observed"]])
    for domain,kind,records in cases:
        eng.reset()
        g=eng.gradient(records,encoded,sig,joint=kind=="joint_batch")
        u=scale(g,-cfg["radius"]/vector_norm(g));del g
        a=eng.encode(u)
        decoded=eng.decode(a)
        ratio=vector_norm(decoded)/vector_norm(u)
        for method,original,reconstruction in (
            ("finite",eng.finite(u),eng.finite(decoded)),
            ("first_order",eng.jvp(u),eng.jvp(decoded))):
            for scope,c in (("all_probes",np.arange(len(original))),("strictly_held_out",strict)):
                row=score(original[c][None,:],reconstruction[c][None,:])
                rows.append(dict(domain=domain,update=kind,readout=method,scope=scope,norm_ratio=ratio,**row))
        del u,decoded
    out=Path(cfg["output"])/"analysis"/"table2"
    write_csv(out/"per_update.csv",rows)
    table=[]
    for readout in ("finite","first_order"):
        for scope in ("all_probes","strictly_held_out"):
            for kind in ("single_token","joint_batch"):
                matching=[r for r in rows if (r["readout"],r["scope"],r["update"])==(readout,scope,kind)]
                table.append(dict(readout=readout,scope=scope,update=kind,N=len(matching),
                                  cosine=float(np.median([r["median_cosine"] for r in matching])),
                                  relative_l2=float(np.median([r["relative_l2"] for r in matching]))))
    write_csv(out/"table2.csv",table)
    selected=Path(cfg["output"])/"analysis"/"intervention"/"selection.json"
    chosen=[r["unit"]-1 for r in read_json(selected).values()] if selected.exists() else list(range(min(6,eng.units.axes.shape[1])))
    coupling=[]
    for k in chosen:
        a=np.zeros(eng.units.axes.shape[1]);a[k]=1
        d=eng.decode(a);decoded=eng.encode(d);del d
        coupling.append(decoded[chosen])
    matrix=np.stack(coupling,axis=1)
    write_csv(out/"coupling.csv",[dict(encoder_unit=int(i)+1,decoder_unit=int(j)+1,value=float(matrix[a,b]))
                                   for a,i in enumerate(chosen) for b,j in enumerate(chosen)])
    write_json(out/"coupling_summary.json",dict(units=[int(k)+1 for k in chosen],selection="intervention units" if selected.exists() else "first six newly fitted axes",
                    relative_frobenius_error=float(np.linalg.norm(matrix-np.eye(len(chosen)))/np.sqrt(len(chosen)))))


def interpretation(cfg):
    """Generate signed source activations and decoder effects, with fresh evidence."""
    eng=ParameterUnits(cfg)
    panel,encoded,sig=load_panel(cfg,"domains","qwen_math")
    # Evaluate on the same seven-domain source contexts, without changing weights.
    probe_panel={**panel,"probes":panel["sources"]}
    norms=np.load(profile_root(cfg,"domains","qwen_math")/"gradient_norm.npy")
    out=Path(cfg["output"])/"analysis"/"interpretation"
    out.mkdir(parents=True,exist_ok=True)
    evidence=[]
    rank=eng.units.axes.shape[1]
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(checkpoint(cfg,"qwen_math"),local_files_only=True)
    rng=np.random.default_rng(cfg["seed"])
    test_keys=set()
    for domain in sorted({r["domain"] for r in panel["sources"]}):
        keys=sorted({r["problem_id"] for r in panel["sources"] if r["domain"]==domain})
        rng.shuffle(keys);test_keys.update(keys[:len(keys)//5])
    def item(r,v):
        p=r["positions"][sig][0];seq=encoded[r["question_id"]]
        return dict(domain=r["domain"],context=tok.decode(seq[max(0,p-35):p]),
                    token=tok.decode([seq[p]]),continuation=tok.decode(seq[p+1:p+15]),
                    value=float(v),problem_id=r["problem_id"])
    for k in range(rank):
        cached=out/f"unit-{k+1:03d}.json"
        if cached.exists():
            evidence.append(read_json(cached));continue
        enc=eng.encoder_direction(k)
        raw=eng.jvp(enc,probe_panel,encoded,sig,metric="loss",fixed_head=False)
        activations=-cfg["radius"]*raw/np.maximum(norms,1e-30)-eng.dual[k]@eng.units.mean
        del enc
        a=np.zeros(rank);a[k]=1.
        d=eng.decode(a)
        effects=eng.jvp(d,probe_panel,encoded,sig)
        def extremes(values,held_out):
            # Keep contexts diverse; select independent problems at each pole.
            selected=[]
            for sign in (1,-1):
                seen=set()
                for i in np.argsort(-sign*values):
                    r=panel["sources"][i]
                    if r["problem_id"] in seen or (r["problem_id"] in test_keys)!=held_out: continue
                    seen.add(r["problem_id"]);selected.append({**item(r,values[i]),"source_index":int(i)})
                    if len(seen)==cfg["interpretation"]["examples_per_sign"]:break
            return selected
        record=dict(unit=k+1,activating_sources=extremes(activations,False),affected_probes=extremes(effects,True))
        selected=[panel["sources"][e["source_index"]] for e in record["affected_probes"]]
        _,vocab=eng.jvp(d,{**panel,"probes":selected},encoded,sig,vocabulary=True)
        del d
        for v in vocab:
            for sign in ("positive","negative"):
                for q in v[sign]:q["token"]=tok.decode([q["token_id"]])
            record["affected_probes"][v["owner"]]["competing_vocabulary"]=v
        write_json(cached,record);evidence.append(record)
        print(f"Interpretation evidence {k+1}/{rank}",flush=True)
    write_json(out/"evidence.json",evidence)
    write_json(out/"annotation_input.json",[
        dict(unit=r["unit"],prompt=cfg["interpretation"]["prompt"],evidence=r) for r in evidence])


def frozen_first_order(cfg):
    """Fixed-rate local control for Fig. 4(c), without an affine mean offset."""
    from .common import DOMAINS
    from .analysis import array
    eng=ParameterUnits(cfg)
    panel,encoded,sig=load_panel(cfg,"domains","qwen_math")
    mat=array(cfg,"math","qwen_math")
    _,full_axes=eng.units.extend(mat,np.arange(mat.shape[1]))
    strict=np.setdiff1d(np.arange(mat.shape[1]),np.r_[eng.units.targets,eng.protocol["observed"]])
    outside=np.setdiff1d(np.arange(mat.shape[1]),eng.units.targets)
    result=[]
    for domain in DOMAINS:
        truth=[];pred=[]
        for r in panel["sources"]:
            if r["split"]!="test" or r["domain"]!=domain:continue
            eng.reset();g=eng.gradient([r],encoded,sig)
            u=scale(g,-cfg["sgd_lr"]);del g
            response=eng.jvp(u);del u
            a=eng.dual@response[eng.units.targets]
            truth.append(response);pred.append(full_axes@a)
        y,x=np.array(truth),np.array(pred)
        for name,c in (("all_probes",np.arange(y.shape[1])),("outside_axis_fit",outside),("strictly_held_out",strict)):
            result.append(dict(domain=domain,scope=name,**score(y[:,c],x[:,c])))
    write_csv(Path(cfg["output"])/"analysis"/"domains"/"frozen_first_order.csv",result)
