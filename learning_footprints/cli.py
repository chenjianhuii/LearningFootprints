"""Reproduce paper experiments from public data, not precomputed results."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
from .common import get_config


def synthetic(cfg):
    """Numerical smoke test, independent of datasets, PyTorch and CUDA."""
    import numpy as np
    from .decomposition import ReferenceSpace,compute_alpha,fit_units,explained_variance
    from .predictors import score,ProfileRidge
    from .common import write_json
    rng=np.random.default_rng(42)
    a=rng.laplace(size=(240,8)); h=rng.normal(size=(128,8))
    f=a@h.T+.01*rng.normal(size=(240,128))
    bank=np.arange(60);train=np.arange(60,180);test=np.arange(180,240);obs=np.arange(32);tgt=np.arange(32,128)
    fit=ProfileRidge.fit(f[np.ix_(bank,obs)])
    pred=fit.decode(fit.encode(f[np.ix_(test,obs)]),f[np.ix_(bank,tgt)])
    space=ReferenceSpace.build(f,bank,tgt)
    u=fit_units(space,compute_alpha(f,bank,obs,train),8,seed=42)
    result=dict(prediction=score(f[np.ix_(test,tgt)],pred),
                low_rank=explained_variance(f,test,tgt,u,compute_alpha(f,bank,obs,test)),
                coefficient_sum_error=float(np.abs(u.coefficients.sum(0)).max()))
    assert result["prediction"]["median_cosine"]>.98 and result["low_rank"]["explained_variance"]>.95
    write_json(Path(cfg["output"])/"smoke"/"results.json",result)
    print(json.dumps(result,indent=2))


def prepare(cfg,kind,model=None):
    from .data import prepare_corpus
    from .panels import prepare_aligned,prepare_native,prepare_matched
    rows=prepare_corpus(cfg)
    if kind=="aligned":return prepare_aligned(cfg,rows)
    if kind=="matched":return prepare_matched(cfg,rows)
    if not model:raise ValueError("Specify --model for a native panel")
    if kind=="domains":prepare_native(cfg,rows,"math",model)
    return prepare_native(cfg,rows,kind,model)


def run(cfg,job,model=None):
    from . import analysis
    from .measurement import measure
    def matrix(kind,m,condition="base"):
        prepare(cfg,kind,m)
        measure(cfg,kind,m,condition=condition)
    def math_basis():
        matrix("math","qwen_math")
        dest=Path(cfg["output"])/"analysis"/"units"/"math"/"qwen_math"/"base"/"equal_norm"/"basis.npz"
        if not dest.exists():analysis.low_rank(cfg)
    if job=="fig1":
        from .intro import run as intro
        intro(cfg)
    elif job in ("fig3a","table1"):
        for m in [model] if model else cfg["aligned"]["models"]:
            matrix("aligned",m);analysis.aligned(cfg,m)
    elif job=="fig3b":
        for m in [model] if model else cfg["scaling"]["models"]:
            matrix("scaling",m);analysis.scaling(cfg,m)
    elif job=="fig4":
        math_basis();matrix("domains","qwen_math");analysis.domains(cfg)
    elif job=="fig5":
        math_basis();matrix("domains","qwen_math")
        from .parameter_space import interpretation
        interpretation(cfg)
    elif job=="table2":
        math_basis();matrix("domains","qwen_math")
        from .parameter_space import decoder_evaluation
        decoder_evaluation(cfg)
    elif job=="fig6":
        math_basis();prepare(cfg,"domains","qwen_math")
        from .intervention import run as intervention
        intervention(cfg)
    elif job=="domain-first-order":
        math_basis();prepare(cfg,"domains","qwen_math")
        from .parameter_space import frozen_first_order
        frozen_first_order(cfg)
    elif job=="optimizer":
        for m in [model] if model else cfg["aligned"]["models"]:
            matrix("aligned",m,"optimizer");analysis.aligned(cfg,m,"optimizer")
    elif job=="temporal":
        from .training import prepare as training_prepare,train,temporal
        prepare(cfg,"aligned")
        m=model or "qwen_math"
        if m=="qwen_math":
            training_prepare(cfg,"training-panel");train(cfg,"train-qwen_math")
        temporal(cfg,m)
        if m=="qwen_math":
            from .error_exchange import run as exchange
            exchange(cfg,"error-exchange-qwen_math")
    elif job=="mixed":
        for m in [model] if model else cfg["scaling"]["models"]:
            matrix("scaling",m);analysis.low_rank(cfg,"scaling",m)
    elif job=="bank-sensitivity":
        math_basis();analysis.reference_bank_sensitivity(cfg)
    elif job=="mixed-overlap":
        math_basis();matrix("scaling","qwen_math")
        dest=Path(cfg["output"])/"analysis"/"units"/"scaling"/"qwen_math"/"base"/"equal_norm"/"basis.npz"
        if not dest.exists():analysis.low_rank(cfg,"scaling","qwen_math")
        analysis.mixed_basis_overlap(cfg)
    elif job=="matched":
        for m in [model] if model else cfg["matched"]["models"]:
            matrix("matched",m);analysis.low_rank(cfg,"matched",m)
    elif job=="norm-stability":
        matrix("math","qwen_math","norm_control")
        for arm in ("equal_norm","natural"):
            analysis.low_rank({**cfg,"axes":{**cfg["axes"],"arm":arm}},"math","qwen_math","norm_control")
        analysis.compare_update_scales(cfg)
    else:raise ValueError(job)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=Path("configs/paper.json"))
    p.add_argument("--output",type=Path)
    p.add_argument("--device")
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("smoke",help="CPU-only numerical test, not a paper result")
    sub.add_parser("data",help="download public datasets and generate new rollouts")
    for command in ("prepare","measure","assemble","analyze"):
        s=sub.add_parser(command)
        s.add_argument("panel",choices=["aligned","math","domains","scaling","matched"])
        s.add_argument("--model",default="qwen_math")
        if command in ("measure","assemble","analyze"):
            s.add_argument("--condition",default="base")
        if command=="measure":s.add_argument("--rows",nargs=2,type=int,metavar=("START","STOP"))
        if command=="analyze":s.add_argument("--arm",default="equal_norm")
    s=sub.add_parser("reproduce")
    s.add_argument("job",choices=["fig1","fig3a","table1","fig3b","fig4","fig5","table2","fig6","domain-first-order","optimizer","temporal","mixed","bank-sensitivity","mixed-overlap","matched","norm-stability"])
    s.add_argument("--model")
    s=sub.add_parser("interpret",help="export fresh signed evidence")
    s=sub.add_parser("annotate",help="join fresh confidence annotations with axis stability")
    s.add_argument("labels",type=Path)
    s=sub.add_parser("intervene",help="run training intervention after fitting a basis")
    s.add_argument("--behavior")
    s=sub.add_parser("plot",help="render paper-style plots from generated CSV files")
    s.add_argument("figure",choices=["fig3","fig4","fig5","fig6"])
    args=p.parse_args(argv)
    cfg=get_config(args.config)
    if args.output:cfg["output"]=str(args.output.resolve())
    if args.device:cfg["device"]=args.device
    if args.command=="smoke":synthetic(cfg)
    elif args.command=="data":
        from .data import prepare_corpus
        prepare_corpus(cfg)
    elif args.command=="prepare":prepare(cfg,args.panel,args.model)
    elif args.command=="measure":
        from .measurement import measure
        measure(cfg,args.panel,args.model,condition=args.condition,row_range=args.rows)
    elif args.command=="assemble":
        from .measurement import assemble
        assemble(cfg,args.panel,args.model,args.condition)
    elif args.command=="analyze":
        from . import analysis
        if args.panel=="aligned":analysis.aligned(cfg,args.model,args.condition)
        elif args.panel=="scaling":analysis.scaling(cfg,args.model)
        elif args.panel=="domains":analysis.domains(cfg)
        else:analysis.low_rank({**cfg,"axes":{**cfg["axes"],"arm":args.arm}},args.panel,args.model,args.condition)
    elif args.command=="reproduce":run(cfg,args.job,args.model)
    elif args.command=="interpret":
        from .parameter_space import interpretation
        interpretation(cfg)
    elif args.command=="intervene":
        from .intervention import run as intervention
        intervention(cfg,only_behavior=args.behavior)
    elif args.command=="annotate":
        from .reports import annotate
        annotate(cfg,args.labels)
    elif args.command=="plot":
        from .reports import plot
        plot(cfg,args.figure)


if __name__=="__main__":main()
