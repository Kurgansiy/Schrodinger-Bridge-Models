"""Summarize Swiss Roll across 100 training seeds at fixed evaluation noise."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

OUT = Path(__file__).parent / 'results/swiss_cycle8_100'
METHODS = ('TSBM','cLV','cTB')
COLORS = ('#165c7d','#a64622','#39805e')


def main():
    with (OUT/'runs.csv').open() as fp:
        rows = list(csv.DictReader(fp))
    values = {(r['method'],int(r['seed']),int(r['cycle'])):100*int(r['right'])/4096
              for r in rows if int(r['total'])==4096 and 0 <= int(r['right']) <= 4096}
    assert len(rows)==len(values)==7200
    reference = json.loads((OUT/'reference.json').read_text())
    target = reference['tilted']*100
    cycles = np.arange(25)
    marks = [6,12,24]
    pair, pax = plt.subplots(1,3,figsize=(11,4.6),sharey=True,layout='constrained')
    learn, lax = plt.subplots(1,3,figsize=(12,4.7),sharey=True,layout='constrained')
    overlay, axis = plt.subplots(figsize=(8, 5), layout='constrained')
    with (OUT/'summary.csv').open('w',newline='') as fp:
        writer=csv.writer(fp, lineterminator="\n")
        writer.writerow(['method','cycle','mean_pct','sd_pp','q05_pct','q95_pct'])
        for m,color,pa,la in zip(METHODS,COLORS,pax,lax):
            data=np.array([[reference['right']*100]+[values[m,s,k] for k in range(1,25)] for s in range(1,101)])
            avg=data.mean(0)
            sd=data.std(0,ddof=1)
            lo,hi=np.percentile(data,[5,95],axis=0)
            axis.fill_between(cycles, lo, hi, color=color, alpha=.10)
            axis.plot(cycles, avg, color=color, label=m, lw=2)
            for k in cycles:
                writer.writerow([m,k,avg[k],sd[k],lo[k],hi[k]])
            print(m,[(k,round(avg[k],3),round(sd[k],3)) for k in marks])
            for i,j in [(6,12),(12,24),(6,24)]:
                d=data[:,j]-data[:,i]
                half=t.ppf(.975,99)*d.std(ddof=1)/10
                print(i,j, 'delta,95%CI',np.round([d.mean(),d.mean()-half,d.mean()+half],3))
            pa.plot(marks,data[:,marks].T,color=color,alpha=.12,lw=.8)
            pa.plot(marks,avg[marks],color=color,lw=3,marker='o',label='Mean')
            pa.set_xticks(marks)
            la.fill_between(cycles,lo,hi,color=color,alpha=.18,label='5th–95th percentiles')
            la.plot(cycles,avg,color=color,lw=2.2,label='Mean')
            la.set_xticks([0,3,6,9,12,15,18,21,24])
            for ax in (la,pa):
                ax.axhline(target,color='#434343',ls='--',lw=1,label=f'Target {target:.2f}%')
                ax.set(title=m,xlabel='Outer cycle')
                ax.grid(axis='y',alpha=.15)
    axis.axhline(target, color='#434343', ls='--', label=f'Tilted target {target:.2f}%')
    axis.set(title='Swiss Roll · 100 seeds (5th–95th percentile bands)',
             xlabel='Outer cycle', ylabel='Endpoints with x > 0 (%)', xticks=[0,3,6,9,12,15,18,21,24])
    axis.legend()
    overlay.savefig(OUT/'learning_overlay.png', dpi=180)
    plt.close(overlay)
    for fig,axes,title,name in [(pair,pax,'Paired training runs · each thin line follows one seed','paired'),
                                (learn,lax,'Learning curves · shaded bands span the central 90% of training seeds','learning')]:
        axes[0].set_ylabel('Endpoints with x > 0 (%)')
        axes[-1].legend(fontsize=8,loc='lower right')
        fig.suptitle(title)
        fig.savefig(OUT/(name+'.png'),dpi=180)
        plt.close(fig)


if __name__=='__main__':
    main()
