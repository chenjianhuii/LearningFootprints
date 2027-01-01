"""Paper analyses over newly measured, problem-disjoint matrices."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .common import DOMAINS,read_json,write_csv,write_json
from .panels import panel_path,load_panel
from .predictors import ProfileRidge,Scores,score
from scipy.optimize import linear_sum_assignment
from .decomposition import (cells,ReferenceSpace,Units,compute_alpha,fit_units,
                            explained_variance,match_axes,coefficients)

# These readers are independent of PyTorch, so analysis can run on CPU.
def profile_root(cfg,kind,model,condition="base"):
    return Path(cfg["output"])/"measurements"/kind/model/condition


def array(cfg,kind,model,arm="equal_norm",metric="log_odds",part="rep",condition="base"):
    root=profile_root(cfg,kind,model,condition)
    if not np.load(root/"committed.npy").all():
        raise ValueError(f"Incomplete measurement: {root}")
    return np.load(root/f"{arm}_{metric}_{part}.npy",mmap_mode="r")


def indices(panel,group,split):
    return np.flatnonzero([r["split"]==split for r in panel[group]])


def balanced_bank(panel,ids,n,seed):
    """Round-robin across problems within each domain, interleave domains."""
    rng=np.random.default_rng(seed)
    from collections import defaultdict,deque
    by_domain=[]
    domains=sorted({panel["sources"][i]["domain"] for i in ids})
    if n%len(domains):
        raise ValueError("Reference budget must divide evenly across active domains")
    for d in domains:
        groups=defaultdict(list)
        for i in ids:
            r=panel["sources"][i]
            if r["domain"]==d: groups[r["problem_id"]].append(int(i))
        queues=[deque(rng.permutation(groups[k]).tolist()) for k in rng.permutation(list(groups))]
        selected=[]
        while len(selected)<n//len(domains):
            if not any(queues): raise ValueError(f"Too few {d} references")
            for q in queues:
                if q: selected.append(q.popleft())
                if len(selected)==n//len(domains): break
        by_domain.append(selected)
    return np.asarray(by_domain).T.ravel()


def predict(matrix,bank,test,observed,targets):
    ridge=ProfileRidge.fit(cells(matrix,bank,observed))
    alpha=ridge.encode(cells(matrix,test,observed))
    return ridge.decode(alpha,cells(matrix,bank,targets))


def aligned(cfg,model,condition="base"):
    panel,_,_=load_panel(cfg,"aligned",model)
    root=profile_root(cfg,"aligned",model,condition)
    bank,test=[indices(panel,"sources",s) for s in ("train","test")]
    obs,tgt=[indices(panel,"probes",s) for s in ("A","B")]
    src=np.array([x["domain"] for x in panel["sources"]])
    probe=np.array([x["domain"] for x in panel["probes"]])
    meta=read_json(root/"measurement.json")
    rows=[]; shares=[]
    for arm,metric,part in meta["keys"]:
        matrix=array(cfg,"aligned",model,arm,metric,part,condition)
        if metric=="error_normalized":
            mass=np.load(root/"baseline_error_mass.npy")
            o,t=obs[mass[obs]>=1e-5],tgt[mass[tgt]>=1e-5]
        else:
            o,t=obs,tgt
        pred=predict(matrix,bank,test,o,t)
        truth=cells(matrix,test,t)
        for sd in DOMAINS:
            for pd in DOMAINS:
                key=np.ix_(src[test]==sd,probe[t]==pd)
                rows.append(dict(model=model,update=arm,metric=metric,component=part,source_domain=sd,target_domain=pd,**score(truth[key],pred[key])))
        if part=="total":
            rep=cells(array(cfg,"aligned",model,arm,metric,"rep",condition),test,t)
            for sd in DOMAINS:
                for pd in DOMAINS:
                    if sd==pd: continue
                    key=np.ix_(src[test]==sd,probe[t]==pd)
                    den=np.square(truth[key]).sum()
                    if den>0:
                        shares.append(dict(model=model,update=arm,metric=metric,source_domain=sd,target_domain=pd,
                                           representation_share=100*(rep[key]*truth[key]).sum()/den))
    out=Path(cfg["output"])/"analysis"/"aligned"/model/condition
    write_csv(out/"domain_scores.csv",rows)
    write_csv(out/"representation_share.csv",shares)
    macro=[]
    for arm,metric,part in meta["keys"]:
        subset=[r for r in rows if (r["update"],r["metric"],r["component"])==(arm,metric,part) and r["source_domain"]!=r["target_domain"]]
        macro.append(dict(model=model,update=arm,metric=metric,component=part,**{k:float(np.mean([r[k] for r in subset])) for k in ("median_cosine","sign_agreement","relative_l2")}))
    for r in macro:
        if r["component"]=="total":
            r["representation_share"]=float(np.mean([x["representation_share"] for x in shares if (x["update"],x["metric"])==(r["update"],r["metric"])]))
    write_csv(out/"table1.csv",macro)
    controls=[]
    if condition=="base":
        factors=cfg["sgd_lr"]*np.load(root/"gradient_norm.npy")/cfg["radius"]
        for part in ("total","rep","head"):
            for metric in ("loss","log_odds"):
                eq=array(cfg,"aligned",model,"equal_norm",metric,part)
                nat=array(cfg,"aligned",model,"natural",metric,part)
                held=test[factors[test]>0]
                fit=ProfileRidge.fit(cells(eq,bank,obs))
                scaled=fit.decode(fit.encode(cells(nat,held,obs)/factors[held,None]),cells(eq,bank,tgt))*factors[held,None]
                controls.append(dict(component=part,metric=metric,case="equal_norm_scaled",**score(cells(nat,held,tgt),scaled)))
                controls.append(dict(component=part,metric=metric,case="natural_refit",**score(cells(nat,held,tgt),predict(nat,bank,held,obs,tgt))))
        write_csv(out/"update_scaling.csv",controls)
        mass=np.load(root/"baseline_error_mass.npy")
        single=np.load(root/"single_token_spans.npy") & (mass>=1e-5)
        o,t=obs[single[obs]],tgt[single[tgt]]
        matched=[]
        for arm in ("equal_norm","natural"):
            for part in ("total","rep","head"):
                normalized=array(cfg,"aligned",model,arm,"error_normalized",part)
                odds=array(cfg,"aligned",model,arm,"log_odds",part)
                matched.append(dict(update=arm,component=part,case="normalized_vs_log_odds",
                                    **score(cells(odds,test,t),cells(normalized,test,t))))
                for metric in ("loss","error_normalized","log_odds"):
                    m=array(cfg,"aligned",model,arm,metric,part)
                    matched.append(dict(update=arm,component=part,case=metric,
                                        **score(cells(m,test,t),predict(m,bank,test,o,t))))
        write_csv(out/"matched_score_comparison.csv",matched)
    if condition=="optimizer":
        for part in ("total","rep","head"):
            sgd=array(cfg,"aligned",model,"natural","log_odds",part,condition)
            adam=array(cfg,"aligned",model,"adamw","log_odds",part,condition)
            frozen=ProfileRidge.fit(cells(sgd,bank,obs));native=ProfileRidge.fit(cells(adam,bank,obs))
            f=frozen.encode(cells(adam,bank,obs)); n=native.encode(cells(adam,bank,obs))
            x=f-f.mean(0); gram=x.T@x; gram.flat[::len(gram)+1]+=.01*max(np.diag(gram).mean(),1e-12)
            adapt=np.linalg.solve(gram,x.T@(n-n.mean(0)))
            testf=frozen.encode(cells(adam,test,obs))
            for label,est in (("frozen_sgd",frozen.decode(testf,cells(sgd,bank,tgt))),
                ("coefficient_adaptation",native.decode((testf-f.mean(0))@adapt+n.mean(0),cells(adam,bank,tgt))),
                ("adamw_refit",predict(adam,bank,test,obs,tgt))):
                controls.append(dict(component=part,case=label,**score(cells(adam,test,tgt),est)))
        write_csv(out/"optimizer_transfer.csv",controls)


def chunk_scores(matrix,bank,test,obs,tgt,chunk_rows=256,chunk_cols=4096):
    """Score large targets without materializing a full dense prediction matrix."""
    ridge=ProfileRidge.fit(cells(matrix,bank,obs))
    alpha=np.concatenate([ridge.encode(cells(matrix,test[i:i+chunk_rows],obs)) for i in range(0,len(test),chunk_rows)])
    acc=Scores(len(test))
    for j in range(0,len(tgt),chunk_cols):
        c=tgt[j:j+chunk_cols]; ref=cells(matrix,bank,c)
        for i in range(0,len(test),chunk_rows):
            r=test[i:i+chunk_rows]
            acc.add(cells(matrix,r,c),ridge.decode(alpha[i:i+len(r)],ref),slice(i,i+len(r)))
    return acc.summary()


def scaling(cfg,model):
    panel,_,_=load_panel(cfg,"scaling",model)
    o,t=[indices(panel,"probes",s) for s in ("A","B")]
    opt=cfg["scaling"]; rng=np.random.default_rng(cfg["seed"]);o=rng.permutation(o)
    rows=[]
    for fold in range(4):
        held=indices(panel,"sources",str(fold))
        pool=np.setdiff1d(np.arange(len(panel["sources"])),held)
        bank=balanced_bank(panel,pool,max(opt["references"]),cfg["seed"]+fold)
        for metric in ("log_odds","loss"):
            for part in ("rep","total"):
                mat=array(cfg,"scaling",model,metric=metric,part=part)
                settings={(n,b,len(t)) for n in opt["references"] for b in opt["observations"]}
                settings|={(max(opt["references"]),max(opt["observations"]),p) for p in opt["target_budgets"]}
                for n,b,p in sorted(settings):
                    rows.append(dict(model=model,metric=metric,component=part,fold=fold,references=n,observed=b,targets=p,
                                     **chunk_scores(mat,bank[:n],held,o[:b],t[:p])))
    out=Path(cfg["output"])/"analysis"/"scaling"/model
    write_csv(out/"fold_scores.csv",rows)
    summary=[]
    for key in sorted({(r["metric"],r["component"],r["references"],r["observed"],r["targets"]) for r in rows}):
        sub=[r for r in rows if (r["metric"],r["component"],r["references"],r["observed"],r["targets"])==key]
        d=dict(zip(("metric","component","references","observed","targets"),key))
        for k in ("median_cosine","relative_l2","sign_agreement"):
            d[k]=float(np.mean([r[k] for r in sub]));d[k+"_std"]=float(np.std([r[k] for r in sub],ddof=1))
        summary.append(d)
    write_csv(out/"scaling.csv",summary)


def split_problem(panel,rows,seed,group="sources"):
    rng=np.random.default_rng(seed)
    keys=sorted({panel[group][i]["problem_id"] for i in rows})
    rng.shuffle(keys);half=set(keys[:len(keys)//2])
    return (np.array([i for i in rows if panel[group][i]["problem_id"] in half]),
            np.array([i for i in rows if panel[group][i]["problem_id"] not in half]))


def low_rank(cfg,kind="math",model="qwen_math",condition="base"):
    panel,_,_=load_panel(cfg,kind,model)
    arm=cfg["axes"].get("arm","equal_norm")
    mat=array(cfg,kind,model,arm=arm,condition=condition)
    if kind in ("math","matched"):
        disc,val,test=[indices(panel,"sources",s) for s in ("discovery","validation","test")]
    else:
        test=indices(panel,"sources","0")
        pool=np.setdiff1d(np.arange(len(panel["sources"])),test)
        rng=np.random.default_rng(cfg["seed"])
        keys=sorted({panel["sources"][i]["problem_id"] for i in pool});rng.shuffle(keys)
        selected=set(keys[:max(1,int(.163*len(keys)))])
        disc=np.array([i for i in pool if panel["sources"][i]["problem_id"] not in selected])
        val=np.array([i for i in pool if panel["sources"][i]["problem_id"] in selected])
    obs,tgt=[indices(panel,"probes",s) for s in ("A","B")]
    root=profile_root(cfg,kind,model,condition)
    mass=np.load(root/"baseline_error_mass.npy")
    obs=obs[mass[obs]>=1e-5]
    opt=cfg["axes"]
    if kind in ("scaling","math","matched"):
        want=cfg["matched"]["observed"] if kind=="matched" else cfg["math"]["observed"]
        if len(obs)<want and kind!="matched":raise ValueError("Insufficient observations after baseline-error-mass filter")
        obs=np.random.default_rng(cfg["seed"]).permutation(obs)[:want]
    bank=balanced_bank(panel,disc,opt["references"],cfg["seed"])
    space=ReferenceSpace.build(mat,bank,tgt)
    alpha=compute_alpha(mat,bank,obs,disc)
    test_alpha=compute_alpha(mat,bank,obs,test)
    validation=cells(mat,val,tgt)
    out=Path(cfg["output"])/"analysis"/"units"/kind/model/condition/arm
    out.mkdir(parents=True,exist_ok=True)
    ranks=[];stability=[];axis_stats=[]
    maxrank=max(opt["ranks"])
    main=None
    for rank in opt["ranks"]:
        for method in opt["methods"]:
            unit=fit_units(space,alpha,rank,method,opt["seeds"][0],opt)
            for mode,a in (("observed_input",test_alpha),("oracle_target",None)):
                ranks.append(dict(rank=rank,method=method,mode=mode,converged=bool(unit.converged),
                                  **explained_variance(mat,test,tgt,unit,a)))
            if method=="ica" and rank==maxrank: main=unit
    if main is None: raise ValueError("ICA must be included in the methods")
    # Match axes at identical targets using held-out activation consistency.
    for seed in opt["seeds"]:
        left,right=split_problem(panel,disc,seed)
        oa,ob=split_problem(panel,obs,seed,group="probes")
        # Source half -> same references; probe half -> same discovery and targets.
        al,ar=compute_alpha(mat,bank,obs,left),compute_alpha(mat,bank,obs,right)
        aa,ab=compute_alpha(mat,bank,oa,disc),compute_alpha(mat,bank,ob,disc)
        previous=None
        for rank in opt["ranks"]:
            u=fit_units(space,alpha,rank,"ica",seed,opt)
            v=fit_units(space,alpha,rank,"ica",seed+1000,opt)
            sl,sr=[fit_units(space,a,rank,"ica",seed,opt) for a in (al,ar)]
            pl,pr=[fit_units(space,a,rank,"ica",seed,opt) for a in (aa,ab)]
            pairs=[("initialization",u,v,rank),("source_split",sl,sr,rank),("probe_split",pl,pr,rank)]
            if previous is not None: pairs.append(("retention",previous,u,previous.axes.shape[1]))
            for label,a,b,den in pairs:
                _,_,cos,corr=match_axes(a,b,validation)
                success=(cos>=.7)&(corr>=.6)
                stability.append(dict(seed=seed,rank=rank,case=label,matched=int(success.sum()) if a.converged and b.converged else 0,
                                      denominator=den,fraction=float(success.sum()/den) if a.converged and b.converged else 0.))
            previous=u
            if rank==maxrank:
                if seed==opt["seeds"][0]:
                    i,j,c1,r1=match_axes(main,sl,validation); i2,j2,c2,r2=match_axes(main,sr,validation)
                    x,y,c3,r3=match_axes(sl,sr,validation)
                    pair={int(a):(int(b),float(c),float(r)) for a,b,c,r in zip(x,y,c3,r3)}
                    lookup={int(a):(int(b),float(c),float(r)) for a,b,c,r in zip(i2,j2,c2,r2)}
                    for a,b,c,r in zip(i,j,c1,r1):
                        b2,k,q=lookup[int(a)]; b3,h,p=pair[int(b)]
                        axis_stats.append(dict(unit=int(a)+1,minimum_absolute_cosine=min(float(c),k,h),
                             activation_correlation=p,consistent_assignment=b2==b3,
                             recurring=bool(b2==b3 and min(float(c),k,h)>=.7 and p>=.6)))
        print(f"{kind}/{model}: stability seed {seed}",flush=True)
    # Validate that coefficients of the recurring axes can also be recovered
    # from the measured observation block, rather than oracle targets.
    actual=coefficients(main,validation)
    va=compute_alpha(mat,bank,obs,val)
    pred=coefficients(main,ProfileRidge.decode(va,space.reference))
    aa=actual-actual.mean(0);bb=pred-pred.mean(0)
    corr=(aa*bb).sum(0)/np.maximum(1e-30,np.linalg.norm(aa,axis=0)*np.linalg.norm(bb,axis=0))
    agreement=(np.sign(actual)==np.sign(pred)).mean(0)
    for item in axis_stats:
        k=item["unit"]-1
        item["prediction_correlation"]=float(corr[k]);item["prediction_sign_agreement"]=float(agreement[k])
        item["predictable_recurring"]=bool(item["recurring"] and corr[k]>=.6 and agreement[k]>=.65)
    main.save(out/"basis.npz")
    write_csv(out/"rank.csv",ranks);write_csv(out/"stability.csv",stability)
    write_csv(out/"axis_stability.csv",axis_stats)
    if kind=="math":
        recurrence_coverage(cfg,mat,test,tgt,main,axis_stats,out)
    write_json(out/"protocol.json",dict(reference_ids=bank.tolist(),observed=obs.tolist(),targets=tgt.tolist(),
                                      validation=val.tolist(),test=test.tolist(),panel=panel["signature"]))
    return out


def domains(cfg):
    model="qwen_math"; panel,_,_=load_panel(cfg,"domains",model)
    math_panel,_,_=load_panel(cfg,"math",model)
    mat=array(cfg,"domains",model); math=array(cfg,"math",model)
    out=Path(cfg["output"])/"analysis"/"domains"
    basis=Path(cfg["output"])/"analysis"/"units"/"math"/model/"base"/"equal_norm"/"basis.npz"
    units=Units.load(basis)
    cols=np.arange(mat.shape[1])
    assert [(r["question_id"],r["positions"]) for r in panel["probes"]]==[(r["question_id"],r["positions"]) for r in math_panel["probes"]]
    _,h_full=units.extend(math,cols);mu_full,_=units.extend(math,cols)
    strict=np.flatnonzero(~np.isin(cols,units.targets))
    src=np.array([r["domain"] for r in panel["sources"]]); split=np.array([r["split"] for r in panel["sources"]])
    plan=read_json(basis.with_name("protocol.json"))
    held_strict=np.setdiff1d(strict,plan["observed"])
    frozen=[]
    for d in DOMAINS:
        ids=np.flatnonzero((src==d)&(split=="test"))
        a=coefficients(units,cells(mat,ids,units.targets))
        for label,c in (("all_probes",cols),("outside_axis_fit",strict),("strict_held_out",held_strict)):
            truth=cells(mat,ids,c); pred=mu_full[c]+a@h_full[c].T
            frozen.append(dict(domain=d,scope=label,**score(truth,pred)))
    write_csv(out/"frozen_math.csv",frozen)

    # Independently fitted domain bases: 400 source rows, fixed fit and target probe blocks.
    rank=cfg["axes"]["ranks"][-1];rng=np.random.default_rng(cfg["seed"])
    fit_cols=rng.permutation(cols)[:cfg["domains"]["fit_probes"]]
    target_cols=np.setdiff1d(cols,fit_cols)
    dictionaries={}
    for d in DOMAINS:
        ids=np.flatnonzero((src==d)&(split=="train"))
        train=rng.choice(ids,cfg["domains"]["fit_sources"],replace=False)
        # Fit directly on measured domain rows, then extend directions through the same
        # reference rows. Identity coefficients produce the measured footprints exactly.
        sp=ReferenceSpace.build(mat,train,fit_cols)
        u=fit_units(sp,np.eye(len(train)),rank,"ica",42,cfg["axes"])
        mu,h=u.extend(mat,target_cols)
        dictionaries[d]=(u,mu,h)
    records=[];matches=[]
    for d,(u,mu,h) in dictionaries.items():
        for e,(v,_,j) in dictionaries.items():
            ids=np.flatnonzero((src==e)&(split=="test"))
            a=coefficients(u,cells(mat,ids,fit_cols))
            records.append(dict(fit_domain=d,test_domain=e,**score(cells(mat,ids,target_cols),mu+a@h.T)))
            hn=h/np.maximum(1e-30,np.linalg.norm(h,axis=0))
            jn=j/np.maximum(1e-30,np.linalg.norm(j,axis=0))
            sim=np.abs(hn.T@jn)
            i,k=linear_sum_assignment(-sim)
            matches.append(dict(domain_a=d,domain_b=e,median_matched_cosine=float(np.median(sim[i,k])),matched_fraction=float(np.mean(sim[i,k]>=.7))))
    write_csv(out/"reconstruction.csv",records);write_csv(out/"axis_matches.csv",matches)


def recurrence_coverage(cfg,matrix,test,targets,units,axis_stats,out):
    selected=np.array([r["unit"]-1 for r in axis_stats if r["recurring"]],dtype=int)
    if not len(selected):
        return
    h=units.axes; gram=h.T@h
    projection=[]; energy=0.; raw_sum=np.zeros(len(targets)); raw_energy=0.
    for off in range(0,len(test),256):
        y=cells(matrix,test[off:off+256],targets)
        raw_sum+=y.sum(0);raw_energy+=np.square(y).sum()
        y-=units.mean;energy+=np.square(y).sum()
        projection.append(y@h)
    z=np.concatenate(projection)
    zgram=z.T@z
    denom=raw_energy-np.square(raw_sum).sum()/len(test)
    full=z@np.linalg.inv(gram)
    def coverage(ix,retain=False):
        g=gram[np.ix_(ix,ix)];zp=z[:,ix]
        if retain:
            a=full[:,ix]
            error=energy-2*np.sum(a*zp)+np.sum((a@g)*a)
        else:
            error=energy-np.trace(np.linalg.solve(g,zgram[np.ix_(ix,ix)]))
        return 1-error/denom
    rows=[dict(case="all",rank=len(gram),explained_variance=coverage(np.arange(len(gram)))),
          dict(case="recurring_refit",rank=len(selected),explained_variance=coverage(selected)),
          dict(case="recurring_retained",rank=len(selected),explained_variance=coverage(selected,True))]
    filtered=np.array([r["unit"]-1 for r in axis_stats if r.get("predictable_recurring")],dtype=int)
    if len(filtered):
        rows.extend([dict(case="predictable_recurring_refit",rank=len(filtered),explained_variance=coverage(filtered)),
                     dict(case="predictable_recurring_retained",rank=len(filtered),explained_variance=coverage(filtered,True))])
    rng=np.random.default_rng(cfg["seed"])
    for i in range(500):
        ix=rng.choice(len(gram),len(selected),replace=False)
        rows.append(dict(case="random_subset",rank=len(ix),draw=i,explained_variance=coverage(ix)))
    write_csv(out/"recurring_coverage.csv",rows)


def compare_update_scales(cfg):
    """Compare axes fitted independently from finite equal-norm/fixed-rate rows."""
    panel,_,_=load_panel(cfg,"math","qwen_math")
    disc,val=[indices(panel,"sources",s) for s in ("discovery","validation")]
    obs,tgt=[indices(panel,"probes",s) for s in ("A","B")]
    banks=balanced_bank(panel,disc,cfg["axes"]["references"],cfg["seed"])
    eq=array(cfg,"math","qwen_math",condition="norm_control")
    nat=array(cfg,"math","qwen_math","natural",condition="norm_control")
    a,b=[ReferenceSpace.build(m,banks,tgt) for m in (eq,nat)]
    al,be=[compute_alpha(m,banks,obs,disc) for m in (eq,nat)]
    rows=[]
    for seed in cfg["axes"]["seeds"]:
        for rank in cfg["axes"]["ranks"]:
            u,v=[fit_units(s,x,rank,"ica",seed,cfg["axes"]) for s,x in ((a,al),(b,be))]
            sim=u.axes.T@v.axes
            i,j=linear_sum_assignment(-np.abs(sim))
            aa=coefficients(u,cells(eq,val,tgt))[:,i];bb=coefficients(v,cells(nat,val,tgt))[:,j]*np.sign(sim[i,j])
            aa-=aa.mean(0);bb-=bb.mean(0)
            corr=(aa*bb).sum(0)/np.maximum(1e-30,np.linalg.norm(aa,axis=0)*np.linalg.norm(bb,axis=0))
            rows.append(dict(seed=seed,rank=rank,matched_fraction=float(np.mean((np.abs(sim[i,j])>=.7)&(corr>=.6))) if u.converged and v.converged else 0.))
    write_csv(Path(cfg["output"])/"analysis"/"norm_stability.csv",rows)


def reference_bank_sensitivity(cfg):
    panel,_,_=load_panel(cfg,"math","qwen_math")
    mat=array(cfg,"math","qwen_math")
    base=Path(cfg["output"])/"analysis"/"units"/"math"/"qwen_math"/"base"/"equal_norm"
    plan=read_json(base/"protocol.json");obs=np.asarray(plan["observed"]);tgt=np.asarray(plan["targets"])
    disc=indices(panel,"sources","discovery");val=np.asarray(plan["validation"])
    validation=cells(mat,val,tgt);rank=max(cfg["axes"]["ranks"])
    rows=[]
    for seed in cfg["axes"]["seeds"][:3]:
        left,right=split_problem(panel,disc,seed)
        for label,n,independent in (("shared_1008",1008,False),("shared_504",504,False),("independent_504",504,True)):
            shared=balanced_bank(panel,disc,n,seed)
            units=[]
            for k,subset in enumerate((disc,left,right)):
                bank=balanced_bank(panel,subset,n,seed+k) if independent else shared
                sp=ReferenceSpace.build(mat,bank,tgt)
                a=compute_alpha(mat,bank,obs,subset)
                units.append(fit_units(sp,a,rank,"ica",seed,cfg["axes"]))
            u,v,w=units
            i,j,c1,r1=match_axes(u,v,validation);a,b,c2,r2=match_axes(u,w,validation);x,y,c3,r3=match_axes(v,w,validation)
            second={int(p):(int(q),float(c),float(r)) for p,q,c,r in zip(a,b,c2,r2)}
            third={int(p):(int(q),float(c),float(r)) for p,q,c,r in zip(x,y,c3,r3)}
            count=0
            for p,q,c in zip(i,j,c1):
                q2,h,_=second[int(p)];q3,k,r=third[int(q)]
                count+=int(q2==q3 and min(float(c),h,k)>=.7 and r>=.6)
            rows.append(dict(seed=seed,case=label,rank=rank,matched=count if all(z.converged for z in units) else 0))
    write_csv(base/"reference_bank_sensitivity.csv",rows)


def mixed_basis_overlap(cfg):
    """Measure newly fitted mixed reference rows on a common Math probe set."""
    from .panels import save_panel
    from .measurement import measure
    mixed_dir=Path(cfg["output"])/"analysis"/"units"/"scaling"/"qwen_math"/"base"/"equal_norm"
    math_dir=Path(cfg["output"])/"analysis"/"units"/"math"/"qwen_math"/"base"/"equal_norm"
    mixed,math=Units.load(mixed_dir/"basis.npz"),Units.load(math_dir/"basis.npz")
    mp,me,_=load_panel(cfg,"scaling","qwen_math");p,e,_=load_panel(cfg,"math","qwen_math")
    sources=[dict(mp["sources"][i]) for i in mixed.reference_ids];probes=[dict(r) for r in p["probes"]]
    encoded={r["question_id"]:me[r["question_id"]] for r in sources}
    encoded.update({r["question_id"]:e[r["question_id"]] for r in probes})
    panel_root=Path(cfg["output"])/"panels"/"basis_transfer"/"qwen_math"
    save_panel(panel_root,sources,probes,{"native":encoded},{},dict(kind="basis_transfer",tokenizers={"qwen_math":"native"}))
    measure(cfg,"basis_transfer","qwen_math")
    b=array(cfg,"basis_transfer","qwen_math")
    h=b[:,math.targets].astype(np.float64).T@mixed.coefficients
    h/=np.maximum(np.linalg.norm(h,axis=0),1e-30)
    sim=math.axes.T@h
    i,j=linear_sum_assignment(-np.abs(sim))
    write_csv(mixed_dir/"math_overlap.csv",[dict(math_axis=int(a)+1,mixed_axis=int(b)+1,absolute_cosine=float(abs(sim[a,b])))
                                           for a,b in zip(i,j)])
