"""Build English Swiss Roll study figures and LaTeX tables from completed runs."""
import json
from pathlib import Path


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
REPORT = OUT.parent
TASKS = {"right_shift": "Right shift", "inner_endpoint": "Inner spiral end",
         "outer_endpoint": "Outer spiral end", "grid_lines": "Grid lines",
         "equal_updates": "Right shift at 3,600 optimizer updates"}
EVENTS = {"right_shift": "x > 0", "inner_endpoint": "Within 0.30 of the inner end",
          "outer_endpoint": "Within 0.30 of the outer end",
          "grid_lines": "Within 0.05 of any half-unit grid line"}
NAMES = {"pref":"Pretrained", "naive_am":"Naive AM", "naive_clv":"Naive cLV",
         "naive_ctb":"Naive cTB", "draft_k":"DRaFT-K", "tsbm":"TSBM",
         "d2e_clv":"D2E-cLV", "d2e_ctb":"D2E-cTB"}
COLORS = dict(zip(NAMES, ["#525b61","#a4540d","#9d3f77","#33858a","#656ca1",
                          "#275f91","#c5582b","#26795a"], strict=True))
FORWARD = list(NAMES)[1:5]
ALTERNATING = list(NAMES)[5:]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":11,
                     "axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42,
                     "axes.titlelocation":"left","savefig.facecolor":"white"})

def save(fig, folder, basename):
    for ext in ("pdf","png"):
        fig.savefig(folder/f"{basename}.{ext}",dpi=160,bbox_inches="tight")
    plt.close(fig)

def draw(ax, q, metric, methods, variance=False, factor=1):
    for method in methods:
        group=q[q.method==method].sort_values("cycle")
        if metric in ("forward_loss","backward_loss"):
            group=group[group.cycle>0]
        x=group.cycle.to_numpy()
        y=group[metric+"_mean"].to_numpy()*factor
        sd=group[metric+"_sd"].to_numpy()*factor
        assert np.isfinite(y).all() and np.isfinite(sd).all()
        if variance:
            y=sd**2
        else:
            ax.fill_between(x,y-sd,y+sd,color=COLORS[method],alpha=.15,linewidth=0)
        ax.plot(x,y,color=COLORS[method],lw=1.65,label=NAMES[method])
    ax.grid(axis="y",alpha=.18)
    end=int(q.cycle.max())
    ax.set(xlim=(0,end),xticks=([0,6,12,18,24] if end==24 else [0,5,10,15,20]))

def learning(folder, title, q, pref, groups):
    fig,axes=plt.subplots(len(groups)+1,2,figsize=(10,2.25*(len(groups)+1)+1),layout="constrained",
                          sharex=True,squeeze=False)
    cols=[("hit_rate",100,"Endpoints in reward region (%)"),("sliced_w1",1,"Sliced Wasserstein-1")]
    for c,(metric,factor,label) in enumerate(cols):
        for row,(heading,methods) in enumerate(groups):
            ax=axes[row,c]
            draw(ax,q,metric,methods,factor=factor)
            ax.axhline(pref[metric+"_mean"]*factor,color="#4c5256",ls=":",lw=1.2)
            if c==0:
                ax.axhline(pref.target_hit_rate_mean*100,color="#1e2225",ls="--",lw=1.1)
            ax.set_title(heading)
            ax.set_ylabel(label)
        # Comparable axes for the two groups. The variance row has its own units.
        limits=[ax.get_ylim() for ax in axes[:-1,c]]
        for ax in axes[:-1,c]: ax.set_ylim(min(v[0] for v in limits),max(v[1] for v in limits))
        ax=axes[-1,c]
        draw(ax,q,metric,[m for _,group in groups for m in group],variance=True,factor=factor)
        ax.set(title="Between-seed variance",ylabel=("Variance (percentage points²)" if c==0 else "Variance (SW1²)"),
               xlabel="Outer cycle",ylim=(0,None))
    handles=[Line2D([],[],color=COLORS[m],label=NAMES[m],lw=2) for _,group in groups for m in group]
    handles.extend([Line2D([],[],color="#4c5256",ls=":",label="Pretrained"),
                    Line2D([],[],color="#1e2225",ls="--",label="Target event rate")])
    fig.legend(handles=handles,loc="outside lower center",ncols=min(5,len(handles)),frameon=False)
    fig.suptitle(title+"\nMean ± 1 sample SD across 30 paired training seeds",fontsize=14)
    save(fig,folder,"learning")

def losses(folder,title,q,groups):
    rows=[(name,methods,"forward_loss") for name,methods in groups]+[("Backward phase",ALTERNATING,"backward_loss")]
    cols=max(len(g) for _,g,_ in rows)
    fig,axes=plt.subplots(len(rows),cols,figsize=(cols*2.7,len(rows)*2.15+.6),layout="constrained",squeeze=False)
    for row,(_,methods,metric) in enumerate(rows):
        for i,ax in enumerate(axes[row]):
            if i>=len(methods):
                ax.set_visible(False)
                continue
            m=methods[i]
            draw(ax,q,metric,[m])
            ax.set(title=NAMES[m],xlabel="Outer cycle",ylabel=metric.replace("_"," ").capitalize())
    fig.suptitle(title+"\nFinal minibatch loss in each phase · mean ± 1 SD across 30 seeds",fontsize=13)
    save(fig,folder,"losses")

def density(folder,title,metas,methods,hits,target_hit):
    eg=next(iter(metas.values()))[0]
    with np.load(eg["target_file"]) as t:
        edges=t["edges"]
        maps={"target":t["target"]}
    with np.load(eg["ref_file"]) as ref:
        counts=np.histogram2d(*np.clip(ref["legacy"],edges[0],edges[-1]).T,bins=edges)[0]
        maps["pref"]=counts/counts.sum()
    for method in methods:
        bucket=metas[method]
        assert sorted(m["config"]["seed"] for m in bucket)==list(range(1,31))
        mass=np.zeros_like(maps["target"])
        for m in bucket:
            assert m["status"]=="finished"
            with np.load(m["dir"]/"maps"/f"{m['final_cycle']:02d}.npz") as z:
                np.testing.assert_array_equal(z["edges"],edges)
                mass+=z["generated"]/30
        maps[method]=mass
    keys=["pref","target",*methods]
    smooth={k:gaussian_filter(maps[k],1)/np.diff(edges)[0]**2 for k in keys}
    assert all(np.isclose(maps[k].sum(),1) for k in keys)
    cols=3
    fig,axs=plt.subplots((len(keys)+2)//3,cols,figsize=(9,2.65*((len(keys)+2)//3)+.6),
                        sharex=True,sharey=True,layout="constrained",squeeze=False)
    for i,ax in enumerate(axs.flat):
        if i>=len(keys):
            ax.set_visible(False)
            continue
        k=keys[i]
        im=ax.imshow(smooth[k].T,origin="lower",extent=[edges[0],edges[-1]]*2,
                     interpolation="nearest",cmap="magma",vmin=0,vmax=max(a.max() for a in smooth.values()))
        name="Reward-tilted target" if k=="target" else NAMES[k]
        rate=target_hit if k=="target" else hits[k]
        ax.set(title=f"{name}   ·   {rate:.2f}%",xlim=(-2.8,2.8),ylim=(-2.8,2.8),xticks=[-2,0,2],yticks=[-2,0,2])
        if i%cols==0: ax.set_ylabel("y")
        if i+cols>=len(keys): ax.set_xlabel("x")
    fig.colorbar(im,ax=[a for a in axs.flat if a.get_visible()],shrink=.77,label="Endpoint probability density")
    fig.suptitle(title+"\nMean final density across 30 seeds · panel labels give reward-region mass",fontsize=13)
    save(fig,folder,"density")

def table(folder,name,title,q,pref,methods,end):
    # Sum paired per-seed measurements before computing dispersion.
    runs = pd.read_csv(REPORT / "final_runs.csv")
    objective = "right_shift" if name == "equal_updates" else name
    runs = runs[runs.objective.eq(objective) & (runs.variant.ne("standard") == (name == "equal_updates"))].copy()
    runs["train_and_sample"] = runs.train_seconds + runs.inference_seconds
    final = q[q.cycle.eq(end)].set_index("method").copy()
    for method in methods:
        times = runs.loc[runs.method.eq(method), "train_and_sample"]
        assert len(times) == 30 and np.isfinite(times).all()
        final.loc[method, ["train_and_sample_mean", "train_and_sample_sd"]] = [times.mean(), times.std()]
    pref = pref.copy()
    pref["train_and_sample_mean"] = pref.train_seconds_mean + pref.inference_seconds_mean
    pref["train_and_sample_sd"] = np.nan
    targets = {"hit_rate": pref.target_hit_rate_mean, "mean_reward": pref.target_reward_mean,
               "hit_gap_pp": 0, "reward_gap": 0}
    groups=[
        ("Reward and target agreement",[("hit_rate","Hit (\\%)",100,2),("hit_gap_pp","Gap (pp)",1,2),
            ("abs_hit_gap_pp","Abs. gap (pp)",1,2),("mean_reward","Reward",1,3),("reward_gap","Reward gap",1,3)]),
        ("Distribution and geometry",[("sliced_w1",r"$\mathrm{SW}_1$",1,4),("sliced_w2_squared",r"$\mathrm{SW}_2^2$",1,4),
            ("endpoint_to_target",r"NN $E\to S$",1,4),("target_to_endpoint",r"NN $S\to E$",1,4)]),
        ("Path costs and timing (lower is better)",[("transport_cost","Transport cost",1,3),
            ("control_energy","Control energy",1,3),("train_seconds","Training (s)",1,3),
            ("inference_seconds","Sampling (s)",1,3),("train_and_sample","Train + sample (s)",1,3)])]
    lines=[r"\begin{table}[p]",r"\centering",r"\small",r"\setlength{\tabcolsep}{4pt}",
           r"\caption{"+title.replace("λ",r"$\lambda$")+f". Final metrics after {end} outer cycles."+"}",
           r"\label{tab:swiss-"+name+"}"]
    for heading,fields in groups:
        lines.extend([r"\begin{tabular}{l"+"r"*len(fields)+"}",r"\toprule",
                      r"\multicolumn{"+str(len(fields)+1)+r"}{l}{\textbf{"+heading+r"}} \\",
                      "Method & "+" & ".join(x[1] for x in fields)+r" \\",r"\midrule"])
        winners = {}
        for field, _, _, _ in fields:
            means = final.loc[methods, field + "_mean"]
            scores = (means - targets[field]).abs() if field in targets else means
            winners[field] = set(scores.index[scores.eq(scores.min())])
        for method in ["pref",*methods]:
            r=pref if method=="pref" else final.loc[method]
            cells=[]
            for field,_,factor,n in fields:
                a=r[field+"_mean"]*factor
                b=r[field+"_sd"]*factor
                mean = f"{a:.{n}f}"
                if method in winners[field]:
                    mean = r"\mathbf{" + mean + "}"
                cells.append(f"${mean}"+(rf"\,\pm\,{b:.{n}f}" if method!="pref" else "")+"$")
            lines.append(NAMES[method]+" & "+" & ".join(cells)+r" \\")
        lines.extend([r"\bottomrule",r"\end{tabular}\par\smallskip"])
    lines+= [r"\begin{minipage}{0.94\linewidth}\footnotesize",
             f"Target hit rate {pref.target_hit_rate_mean*100:.2f}"+r"\%, target mean reward "+f"{pref.target_reward_mean:.4f}.",
             r"Entries are means $\pm$ one sample SD across 30 training seeds. Pretrained is a single fixed evaluation.",
             r"Bold marks the best unrounded mean among the fine-tuned methods. Hit rate and reward are ranked by proximity to the target, and signed gaps by proximity to zero. For all remaining columns, smaller is better.",
             r"Gaps are model minus target. Abs. gap averages the absolute error per seed. pp denotes percentage points.",
             r"SW uses 128 projections to the tilted reference. NN is mean nearest-neighbor distance between endpoints (E) and held-out spiral points (S). Lower distances indicate closer agreement.",
             r"Training excludes evaluation. Sampling covers generation of 4,096 endpoints on Apple MPS. Train + sample sums these times per seed.",
             r"\end{minipage}",r"\end{table}"]
    (folder/"metrics.tex").write_text("\n".join(lines)+"\n")

def main():
    summaries=pd.read_csv(REPORT/"cycle_summary.csv")
    metas=[]
    for p in (ROOT/"runs").glob("*/run.json"):
        m=json.loads(p.read_text()); m["dir"]=p.parent;metas.append(m)
    assert len(metas)==934
    includes=[]; variance=[]
    for name,caption in TASKS.items():
        obj="right_shift" if name=="equal_updates" else name
        block=summaries[summaries.objective==obj]
        pref=block[(block.method=="pref")&(block.variant=="standard")].iloc[0]
        equal=name=="equal_updates"
        q=block[(block.method!="pref") & ((block.variant!="standard") if equal else (block.variant=="standard"))]
        groups=[("Alternating methods",ALTERNATING)] if equal else [("Forward-only methods",FORWARD),("Alternating methods",ALTERNATING)]
        methods=[m for _,group in groups for m in group]
        end=20 if equal else 24
        assert len(q)==len(methods)*(end+1) and q.seeds.eq(30).all()
        strength=int(q.strength.iloc[0])
        heading=f"{caption} (λ = {strength})"
        folder=OUT/name;folder.mkdir(exist_ok=True)
        selected={method:[m for m in metas if m["config"]["objective"]==obj and m["config"]["method"]==method and
                          (m["config"]["variant"]!="standard")==equal] for method in methods}
        hits={m:100*q[(q.method==m)&(q.cycle==end)].iloc[0].hit_rate_mean for m in methods}
        hits["pref"]=100*pref.hit_rate_mean
        learning(folder,heading,q,pref,groups)
        losses(folder,heading,q,groups)
        density(folder,heading,selected,methods,hits,100*pref.target_hit_rate_mean)
        table(folder,name,heading,q,pref,methods,end)
        includes.append(r"\input{"+name+r"/metrics.tex}\clearpage")
        for metric,factor in [("hit_rate",100),("sliced_w1",1),("forward_loss",1),("backward_loss",1)]:
            for _,r in q[q[metric+"_sd"].notna()].iterrows():
                variance.append((name,NAMES[r.method],r.cycle,metric+("_percent" if factor==100 else ""),
                                 r[metric+"_mean"]*factor,r[metric+"_sd"]*factor,(r[metric+"_sd"]*factor)**2,30))
    pd.DataFrame(variance,columns=["study","method","cycle","metric","mean","sample_sd","sample_variance","seeds"]).to_csv(OUT/"learning_statistics.csv",index=False)
    (OUT/"tables.tex").write_text("\n".join([r"\documentclass[10pt]{article}",r"\usepackage[a4paper,margin=18mm]{geometry}",
                 r"\usepackage{booktabs}",r"\begin{document}",*includes,r"\end{document}"])+"\n")

if __name__=="__main__":
    main()
