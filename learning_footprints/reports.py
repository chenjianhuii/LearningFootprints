"""Paper-style figures and qualitative annotation summaries."""
from pathlib import Path
import csv
import numpy as np
from .common import read_json,write_csv,DOMAINS


def read_csv(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))


def annotate(cfg,labels):
    """Labels are newly supplied by a human or an explicitly chosen judge."""
    base=Path(cfg["output"])/"analysis"
    rows=read_csv(base/"units"/"math"/"qwen_math"/"base"/"equal_norm"/"axis_stability.csv")
    records=read_json(labels)
    annotations={int(r["unit"]):r for r in records}
    if len(annotations)!=len(records) or set(annotations)!={int(r["unit"]) for r in rows}:
        raise ValueError("Provide exactly one fresh confidence label per fitted axis")
    for r in rows:
        label=annotations[int(r["unit"])]
        if label["confidence"] not in ("low","medium","high") or not label.get("description"):
            raise ValueError("Every label needs description and low/medium/high confidence")
        r.update(description=label["description"],confidence=label["confidence"])
    write_csv(base/"interpretation"/"stability_confidence.csv",rows)


def plot(cfg,figure):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#273443","axes.edgecolor":"#9ba6b2",
                         "grid.color":"#dbe2e7","grid.alpha":.7,"pdf.fonttype":42})
    root=Path(cfg["output"])/"analysis";dest=Path(cfg["output"])/"figures";dest.mkdir(parents=True,exist_ok=True)
    names=["†GSM","GSM","†Hard","Hard","Instr","Text","Code"]
    blue,green,red,gray="#226d9d","#238476","#b65354","#87939d"
    def label(ax,s):ax.text(-.12,1.06,s,transform=ax.transAxes,weight="bold",fontsize=11)
    def save(fig,name):
        fig.savefig(dest/(name+".pdf"),bbox_inches="tight",pad_inches=.06);plt.close(fig)
    if figure=="fig3":
        models=cfg["aligned"]["models"]
        fig,axes=plt.subplots(2,3,figsize=(7.2,4.4),layout="constrained")
        for ax,m in zip(axes.flat,models):
            rows=read_csv(root/"aligned"/m/"base"/"domain_scores.csv")
            cell={(r["source_domain"],r["target_domain"]):float(r["median_cosine"]) for r in rows
                  if (r["update"],r["metric"],r["component"])==("equal_norm","log_odds","rep")}
            matrix=np.array([[cell[a,b] for b in DOMAINS] for a in DOMAINS])
            im=ax.imshow(matrix,cmap="GnBu",vmin=.7,vmax=1,aspect="equal")
            ax.set_title(m.replace("_"," "));ax.set_xticks(range(7),names,rotation=45,ha="right")
            ax.set_yticks(range(7),names)
            ax.set_xticks(np.arange(-.5,7,1),minor=True);ax.set_yticks(np.arange(-.5,7,1),minor=True)
            ax.grid(which="minor",color="white",linewidth=1.5);ax.tick_params(which="minor",bottom=False,left=False)
        fig.colorbar(im,ax=list(axes.flat),label="Cosine similarity",shrink=.8);save(fig,"fig3a")
        fig,axes=plt.subplots(2,2,figsize=(6.5,3.7),sharex=True,layout="constrained")
        for j,m in enumerate(cfg["scaling"]["models"]):
            rows=read_csv(root/"scaling"/m/"scaling.csv");max_t=max(cfg["scaling"]["target_budgets"])
            for i,part in enumerate(("total","rep")):
                ax=axes[i,j];refs=cfg["scaling"]["references"]
                for k,n in enumerate(refs):
                    a=sorted([r for r in rows if r["metric"]=="log_odds" and r["component"]==part and int(r["references"])==n and int(r["targets"])==max_t],key=lambda r:int(r["observed"]))
                    x=[int(r["observed"]) for r in a];y=np.array([float(r["median_cosine"]) for r in a]);sd=np.array([float(r["median_cosine_std"]) for r in a])
                    c=plt.get_cmap("GnBu")(.35+.6*k/max(1,len(refs)-1));ax.plot(x,y,marker="o",ms=3,color=c,label=str(n));ax.fill_between(x,y-sd,y+sd,color=c,alpha=.10)
                ax.set_xscale("log");ax.grid();ax.set_ylabel(part.title()+" cosine")
                if i==0:ax.set_title(m)
        axes[0,0].legend(title="Reference sources",ncol=2,fontsize=7);fig.supxlabel("Observed probes (# tokens)");save(fig,"fig3b_observed")
        fig,axes=plt.subplots(2,2,figsize=(6,3.6),sharex=True,layout="constrained")
        for m,c in zip(cfg["scaling"]["models"],(green,blue)):
            rows=read_csv(root/"scaling"/m/"scaling.csv")
            for i,part in enumerate(("total","rep")):
                for j,metric in enumerate(("median_cosine","sign_agreement")):
                    ax=axes[i,j];a=sorted([r for r in rows if r["metric"]=="log_odds" and r["component"]==part and int(r["references"])==max(cfg["scaling"]["references"]) and int(r["observed"])==max(cfg["scaling"]["observations"])],key=lambda r:int(r["targets"]))
                    ax.plot([int(r["targets"]) for r in a],[float(r[metric]) for r in a],marker="o",ms=3,color=c,label=m)
                    if i==0:ax.set_title(metric.replace("_"," ").title())
                    if j==0:ax.set_ylabel(part.title())
                    ax.grid()
        axes[0,0].legend(fontsize=7);fig.supxlabel("Target probes (# tokens)");save(fig,"fig3b_targets")
    elif figure=="fig4":
        basis=root/"units"/"math"/"qwen_math"/"base"/"equal_norm"
        fig,axes=plt.subplots(2,3,figsize=(9,5.8),layout="constrained")
        ax=axes[0,0];rank=read_csv(basis/"rank.csv")
        for mode,style in (("observed_input","-"),("oracle_target","--")):
            points=[r for r in rank if r["method"]=="ica" and r["mode"]==mode]
            ax.plot([int(r["rank"]) for r in points],[100*float(r["explained_variance"]) for r in points],style,marker="o",color=blue,label=mode.replace("_"," "))
        ax.set(xscale="log",xlabel="Rank",ylabel="Explained variance (%)");ax.legend(fontsize=7);ax.grid()
        ax=axes[0,1];sr=read_csv(basis/"stability.csv")
        for case,c in zip(("initialization","source_split","probe_split","retention"),("#bd9148",green,blue,red)):
            ks=sorted({int(r["rank"]) for r in sr if r["case"]==case});v=[[float(r["fraction"])*100 for r in sr if r["case"]==case and int(r["rank"])==k] for k in ks]
            ax.plot(ks,[np.mean(x) for x in v],marker="o",color=c,label=case.replace("_"," "))
        ax.set(xscale="log",xlabel="Rank",ylabel="Matched axes (%)");ax.legend(fontsize=7);ax.grid()
        ax=axes[0,2];rows=read_csv(root/"domains"/"frozen_math.csv")
        for scope,mark in (("all_probes","o"),("outside_axis_fit","s")):
            ax.scatter([float(next(r["median_cosine"] for r in rows if r["domain"]==d and r["scope"]==scope)) for d in DOMAINS],range(7),marker=mark,color=blue,label=scope.replace("_"," "))
        ax.set_yticks(range(7),names);ax.invert_yaxis();ax.set_xlabel("Cosine similarity");ax.legend(fontsize=7);ax.grid()
        for ax,filename,key,xkey,ykey,metric in ((axes[1,0],"reconstruction.csv","median_cosine","test_domain","fit_domain","Cosine"),(axes[1,1],"axis_matches.csv","matched_fraction","domain_b","domain_a","Matched axes")):
            rows=read_csv(root/"domains"/filename);cells={(r[ykey],r[xkey]):float(r[key]) for r in rows}
            im=ax.imshow([[cells[a,b] for b in DOMAINS] for a in DOMAINS],vmin=0,vmax=1,cmap="GnBu")
            ax.set_xticks(range(7),names,rotation=45,ha="right");ax.set_yticks(range(7),names)
            fig.colorbar(im,ax=ax,location="top",label=metric,shrink=.8)
        ax=axes[1,2];p=root/"interpretation"/"stability_confidence.csv"
        rows=read_csv(p if p.exists() else basis/"axis_stability.csv")
        for conf,c,m in (("low",gray,"o"),("medium","#d28a61","s"),("high",green,"^"),(None,blue,"o")):
            data=[r for r in rows if r.get("confidence")==conf]
            if data:ax.scatter([float(r["minimum_absolute_cosine"]) for r in data],[float(r["activation_correlation"]) for r in data],s=9,alpha=.75,color=c,marker=m,label=conf or "Unannotated")
        ax.axvline(.7,color=gray,ls="--",lw=.8);ax.axhline(.6,color=gray,ls="--",lw=.8)
        ax.set(xlabel="Minimum absolute cosine",ylabel="Activation correlation");ax.legend(fontsize=7)
        for i,ax in enumerate(axes.flat):label(ax,chr(97+i))
        save(fig,"fig4")
    elif figure=="fig5":
        # A fresh evidence index rather than claiming historical unit IDs.
        rows=read_json(root/"interpretation"/"evidence.json")
        with (dest/"fig5_examples.md").open("w") as f:
            for r in rows:
                f.write(f"## Unit {r['unit']:03d}\n\n")
                for field in ("activating_sources","affected_probes"):
                    f.write(f"### {field.replace('_',' ').title()}\n")
                    for e in r[field]:
                        f.write(f"- {e['value']:+.5g}: {e['context']!r} **{e['token']!r}** {e['continuation']!r}\n")
    elif figure=="fig6":
        from collections import defaultdict
        rows=read_csv(root/"intervention"/"trajectory_and_specificity.csv")
        groups=list(read_json(root/"intervention"/"selection.json"))
        mult=max(cfg["intervention"]["multipliers"])
        fig,axes=plt.subplots(2,3,figsize=(8.8,3.8),layout="constrained",sharex=True)
        for ax,b in zip(axes.flat,groups):
            data=[r for r in rows if r["unit_behavior"]==b and r["behavior"]==b and int(r["multiplier"])==mult]
            for arm,c,ls in (("amplify",green,"-"),("ablate",red,"-"),("normal",gray,"-"),("random",gray,"--")):
                points=defaultdict(list)
                for r in data:
                    if r["arm"]==arm or arm=="random" and r["arm"].startswith("random_"):
                        points[int(r["step"])].append(float(r["difference_millinats"]))
                ax.plot(sorted(points),[np.mean(points[k]) for k in sorted(points)],color=c,ls=ls,label=arm)
            ax.set_title(b.replace("_"," "));ax.grid()
        axes[0,0].legend(fontsize=7,ncol=2);fig.supxlabel("Training step");fig.supylabel("Difference vs. SGD (millinats)");save(fig,"fig6a")
        fig,axes=plt.subplots(2,1,figsize=(4,6.2),layout="constrained")
        matrices=[]
        for arm in ("amplify","ablate"):
            matrices.append(np.array([[np.mean([float(r["difference_millinats"]) for r in rows if r["unit_behavior"]==a and r["behavior"]==b and r["arm"]==arm and int(r["step"])==cfg["intervention"]["steps"] and int(r["multiplier"])==mult]) for b in groups] for a in groups]))
        limit=np.max(np.abs(matrices))
        for ax,mat,arm in zip(axes,matrices,("Amplify","Ablate")):
            im=ax.imshow(mat,vmin=-limit,vmax=limit,cmap="RdBu_r");ax.set_title(arm)
            for (i,j),v in np.ndenumerate(mat):ax.text(j,i,f"{v:.1f}",ha="center",va="center",fontsize=7,color="white" if abs(v)>.65*limit else "black")
            ax.set_xticks(range(len(groups)),[b.replace("_"," ") for b in groups],rotation=40,ha="right",fontsize=7)
            ax.set_yticks(range(len(groups)),[b.replace("_"," ") for b in groups],fontsize=7)
        fig.colorbar(im,ax=list(axes),label="Difference vs. SGD (millinats)",shrink=.7);save(fig,"fig6b")
