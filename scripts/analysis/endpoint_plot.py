"""End-spin propagation and finite-width drift, from registered power iterations."""
from pathlib import Path
import hashlib
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[2]
base=root/'dev_artifacts/physics'
raw=base/'endpoints1/raw.jsonl'
info=json.loads((raw.parent/'summary.json').read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert info['outputs'][str(raw.relative_to(root))]==sha(raw)
for f,d in info['fingerprints'].items():
    assert sha(root/f)==d
cfg=json.loads((base/'endpoints_design.json').read_text())
rows=[json.loads(l) for l in raw.read_text().splitlines()]
assert len(rows)==info['completed']==16 and all(r['status']=='completed' for r in rows)
assert all(len(r['data'])==21 for r in rows)
gap,=[r['gamma'] for r in map(json.loads,(base/'width1/width.jsonl').read_text().splitlines())
      if r['width']==32 and abs(r['x']-math.asinh(1)/2)<1e-12]
fig,axes=plt.subplots(2,3,figsize=(7.35,4.25),sharey='row')
styles=[('s','#c85416'),('^','#158577'),('D','#8d5f9d')]
for i,(x,y) in enumerate(cfg['site_fractions']):
    a,b=axes[:,i]
    a.set_title(['Midpoint','Quarter point','Quarter to midpoint'][i],fontsize=10)
    def entries(r):
        return [d for d in r['data'] if (d['x'],d['y'])==(x,y)]
    ref=entries(rows[0])
    a.plot([d['u'] for d in ref],[d['limit'] for d in ref],'k--',lw=1.2,label='Heat kernel')
    a.plot([d['u'] for d in ref],[32*(math.sqrt(2)-1)*math.exp(-1024*d['u']*gap) for d in ref],
           color='#475674',ls=':',lw=1.6,label='Full upper bound')
    b.axhline(ref[2]['limit'],ls='--',color='k',lw=1.2)
    for j,(mark,color) in enumerate(styles):
        bywidth={r['w']:entries(r) for r in rows if r['b']==j}
        opts=dict(marker=mark,color=color,ms=3,lw=1,label=f'$b={j}$')
        a.plot([d['u'] for d in ref],[d['scaled'] for d in bywidth[32]],**opts)
        assert ref[2]['u']==.125
        b.plot(list(bywidth),[v[2]['scaled'] for v in bywidth.values()],**opts)
    a.set_xlabel('$M/W^2$')
    a.set_xticks([.0625,.125,.1875,.25],['1/16','1/8','3/16','1/4'])
    b.set_xlabel('Width $W$')
    b.set_xticks([8,16,24,32,48,56])
    for ax in [a,b]:
        ax.tick_params(labelsize=8)
        ax.grid(axis='y',alpha=.2)
        ax.set_ylim(bottom=0)
        for side in ['right','top']:
            ax.spines[side].set_visible(False)
axes[0,0].set_ylabel(r'$t W\,\tau_b$ at $W=32$',fontsize=9)
axes[1,0].set_ylabel(r'$t W\,\tau_b$ at $M/W^2=1/8$',fontsize=9)
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=5,loc='upper center',frameon=False,fontsize=9)
fig.tight_layout(rect=[0,0,1,.93],pad=.4,w_pad=.7,h_pad=.7)
fig.savefig(root/'paper/generated/endpoints.pdf',metadata={'CreationDate':None})

profiles=[json.loads(l) for l in (base/'profile1/raw.jsonl').read_text().splitlines()]
assert len(profiles)==9 and all(r['status']=='completed' for r in profiles)
full={r['w']:r['full_scaled'] for r in profiles if 'full_scaled' in r}
window=[json.loads(l) for l in (base/'window1/raw.jsonl').read_text().splitlines()]
assert len(window)==18 and all(r['status']=='completed' for r in window)
fig,axes=plt.subplots(1,3,figsize=(7.35,2.45))
by={(r['w'],r['x']):r for r in window}
widths=sorted({w for w,x in by})
mid=[by[w,0] for w in widths]
for j,(mark,color) in enumerate(styles[:2]):
    key=str(j)
    opts=dict(marker=mark,color=color,ms=4,lw=1,label=f'$b={j}$')
    bound=[(math.log(r[key]/(r['t']*r['w']))+r['m']*r['gamma'])/r['w'] for r in mid]
    bound_opts=dict(opts)
    if j==0:
        bound_opts['label']=r'$b=0$ lower bound'
    elif j==1:
        bound_opts['label']=r'$b=1$ lower bound'
    axes[0].plot(widths,bound,**bound_opts)
    exact=[math.log(r[key]/full[r['w']])/r['w'] for r in mid]
    axes[0].plot(widths,exact,marker=mark,color=color,mfc='white',ms=5,ls='--',lw=.8,label=('Actual correlation' if j==0 else None))
    for ax,x in zip(axes[1:],[-1,1]):
        ax.plot(widths,[(by[w,x][key]/by[w,x]['t'])/(by[w,0][key]/by[w,0]['t']) for w in widths],**opts)
axes[0].axhline(math.pi/16,c='k',ls='--',lw=1)
axes[0].set_title('(a) Log distortion / width',fontsize=9)
for ax,x,label in zip(axes[1:],[-1,1],['b','c']):
    ax.axhline(math.exp(x/2),c='k',ls='--',lw=1)
    ax.set_title(f'({label}) Response ratio, $x={x}$',fontsize=9)
axes[0].legend(loc='lower right',fontsize=8,frameon=False)
for ax in axes:
    ax.set_xticks(widths)
    ax.tick_params(labelsize=8)
    ax.set_xlabel('Width $W$',fontsize=9)
    ax.grid(axis='y',alpha=.2)
    for side in ['right','top']:
        ax.spines[side].set_visible(False)
fig.tight_layout(pad=.5)
fig.savefig(root/'paper/generated/window.pdf',metadata={'CreationDate':None})

fig,axes=plt.subplots(1,3,figsize=(7.35,2.35))
for key,mark,col,label in [('exact','o','#283958','Full'),('0','s','#c85416','$b=0$'),('1','^','#158577','$b=1$')]:
    data={r['w']:r['profiles'][1][key] for r in profiles if key in r['profiles'][1]}
    opts=dict(marker=mark,color=col,ms=3,lw=1.1,label=label)
    axes[0].plot([i/56 for i in range(1,57)],[56*x for x in data[56]],markevery=6,**opts)
    axes[1].plot(list(data),[w*r[w//2-1] for w,r in data.items()],**opts)
    axes[2].plot(list(data),[sum(r) for r in data.values()],**opts)
for ax,title,tag in zip(axes,['(a) Transverse profile','(b) Midpoint','(c) Integrated response'],
        [r'$tW\tau$',r'$tW\tau$',r'$\sum_{s^\prime}t\tau$']):
    ax.set_title(title,fontsize=9)
    ax.set_ylabel(tag,fontsize=8,labelpad=2)
    ax.set_ylim(bottom=0)
    ax.grid(axis='y',alpha=.2)
    ax.tick_params(labelsize=7)
    for side in ['right','top']:
        ax.spines[side].set_visible(False)
for ax in axes[1:]:
    ax.set_xscale('log',base=2)
    ax.set_xticks([8,24,56,192,384],[8,24,56,192,384])
    ax.set_xlabel('Width $W$',fontsize=8)
axes[0].set_xlabel(r"Position $s^\prime/W$",fontsize=8)
axes[2].legend(frameon=False,fontsize=7,ncol=3,loc='lower right',columnspacing=.75,handlelength=1.1,handletextpad=.4)
fig.tight_layout(pad=.5)
fig.savefig(root/'paper/generated/profile.pdf',metadata={'CreationDate':None})

tower=[r for r in map(json.loads,(base/'tower1/raw.jsonl').read_text().splitlines())
       if r['kind']=='matrix_free' and r['b']==1]
assert len(tower)==8 and all(r['status']=='completed' for r in tower)
fig,ax=plt.subplots(figsize=(3.55,2.15))
for key,name,color,s in [('gaps','$b=1$','#158577','o'),('exact','Full','#283958','s')]:
    for j in (1,2):
        ax.plot([r['width'] for r in tower],[r[key][j]/r[key][0] for r in tower],
                marker=s,color=color,ms=3,lw=1.1,ls='-' if j==1 else '--',label=name+', $j='+str(j+1)+'$')
for ratio in (3,4,5,9):
    ax.axhline(ratio,ls=':',color='.6',lw=.7,zorder=0)
ax.set_xticks([4,12,24,32,48,64])
ax.set_yticks([3,4,5,7,9])
ax.set_xlabel('Width $W$',fontsize=8)
ax.set_ylabel('Ratio to first gap',fontsize=8)
ax.tick_params(labelsize=7)
ax.set_ylim(2.45,9.6)
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.21),ncol=4,frameon=False,fontsize=6.4,
          handlelength=1.3,columnspacing=1,handletextpad=.35)
fig.tight_layout(pad=.4)
fig.savefig(root/'paper/generated/gap_ratios.pdf',metadata={'CreationDate':None})
