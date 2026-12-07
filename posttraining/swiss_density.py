"""Clouds and held-out marginal diagnostics for seed 1 of the Swiss Roll sweep."""
import csv
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import wasserstein_distance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

out = Path(__file__).parent/'results/swiss_clouds24'
methods = ['TSBM','cLV','cTB']
base = np.load(out/'baseline.npy')
starts = np.load(out/'starts.npy')
weights = np.exp(base[:,0].astype(float))
ends = {(k,m): np.load(out/f'{m}_1_{k}.npy') for k in [24] for m in methods}
previous = { (int(r['cycle']),r['method']):int(r['right']) for r in csv.DictReader(
    (out.parent/'swiss_cycle8_100/runs.csv').open()) if int(r['seed'])==1}
for key,p in ends.items():
    assert p.shape==(4096,2) and (p[:,0]>0).sum()==previous[key]
edges = np.linspace(-4.5,4.5,181)
def density(p,w=None):
    h = np.histogram2d(*p.T,bins=edges,weights=w)[0] / (len(p) if w is None else w.sum())
    return gaussian_filter(h.T,1.6)/.05**2
fixed = [density(starts),density(base),density(base,weights)]
maps = {k:density(p) for k,p in ends.items()}
limit = max(a.max() for a in [*fixed,*maps.values()])
labels = ['Source samples','Pretrained bridge','Target: endpoints weighted by exp(x)']
def panel(ax,h,label):
    im=ax.imshow(h,extent=(edges[0],edges[-1],edges[0],edges[-1]),origin='lower',
                 cmap='magma',vmin=0,vmax=limit)
    ax.set(title=label,xlim=(-3.5,3.5),ylim=(-3.5,3.5),xticks=[-2,0,2],yticks=[-2,0,2])
    return im

fig,axes=plt.subplots(2,3,figsize=(10,6.6),layout='constrained')
for ax,h,title in zip(axes.flat,fixed+[maps[24,m] for m in methods],labels+methods):
    im=panel(ax,h,title)
fig.colorbar(im,ax=axes,label='Density')
fig.suptitle('Swiss Roll · after 24 outer cycles · seed 1')
fig.savefig(out/'final.png',dpi=180)
plt.close(fig)
