"""Rebuild all direct threshold and compression panels from saved measurements."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'dev_artifacts/physics'
OUT = ROOT/'paper/generated'
MU = (2-math.sqrt(2))/4
COLORS = ['#144a77','#c14d21','#097864','#843a76']
plt.rcParams.update({'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,
                     'lines.markersize':4,'lines.linewidth':1.3,'legend.fontsize':7.5})


def read(name):
    raw = (BASE/name/'raw.jsonl').read_bytes()
    meta = json.loads((BASE/name/'runtime.json').read_text())
    assert sha256(raw).hexdigest()==meta['sha256']
    rows = list(map(json.loads,raw.splitlines()))
    if name=='cap1':
        assert len(rows)==1 and rows[0]['status']=='failed'
    else:
        assert len(rows)==meta['scheduled']==meta['completed'] and all(r['status']=='completed' for r in rows)
    return rows


def calculate():
    read('cap1')
    obs = [r for name in ['cap2','cap3','cap4','aniso1','aniso2'] for r in read(name)]
    raw = {(r.get('s',1),r['w'],r['b']):r for r in obs}
    assert len(raw)==len(obs)==213
    rows = []
    for (s,w,b),r in sorted(raw.items()):
        full = raw[s,w,w//2]
        m,var = full['even']['moments']
        g = r['gap']
        _,e0,e1 = r['even']['history'][-1]
        _,o0,o1 = r['odd']['history'][-1]
        lo,hi = math.log(e0/o1),math.log(e1/o0)
        assert hi-lo < 4.01e-11 and lo-1e-14<=g<=hi+1e-14
        deficit = math.log(full['even']['root']/r['even']['root'])
        mu = .5-math.hypot(1,s)*math.atan(s)/(math.pi*s)
        rows.append(dict(s=s,w=w,b=b,d=2*b/w,mu=mu,mean=m,var=var,gap=g,lo=lo,hi=hi,
                    ratio=g/full['gap'],logloss=deficit,z=r['even']['square']/full['even']['square'],
                    x1=(2*b-mu*w)/math.sqrt(w*math.log(w)),x2=(2*b-m)/math.sqrt(w),
                    wg=w*g,w2g=w*w*g))
    data = pd.DataFrame(rows)
    data.to_csv(BASE/'analysis/caps.csv',index=False)
    minimum = []
    for (s,w),part in data.groupby(['s','w']):
        assert part.b.tolist()==list(range(w//2+1))
        q = part.iloc[-1]
        record = dict(s=s,w=w,m=q['mean'],v=q['var'])
        for tol in [1,5,10]:
            cut = 1-tol/100
            assert ((part.hi/q.lo < cut) | (part.lo/q.hi > cut)).all()
            record[f'b{tol}'] = int(part.loc[abs(part.ratio-1)<=tol/100,'b'].min())
        minimum.append(record)
    mins = pd.DataFrame(minimum)
    print(mins.to_string(index=False))
    mins.to_csv(BASE/'analysis/cap_min.csv',index=False)
    print('Max log spread, max residual, max dense error, max Jacobi error',
          max(data.hi-data.lo),max(r[k]['residual'] for k in ('even','odd') for r in obs),
          max(r[k].get('dense_error',0) for k in ('even','odd') for r in obs),
          max(r.get('jacobi_error',0) for r in obs))
    overlap = []
    for r in map(json.loads,(BASE/'critical1/raw.jsonl').read_text().splitlines()):
        key = (1,r['width'],r['b'])
        if key in raw:
            overlap.append(abs(r['gamma']-raw[key]['gap']))
    assert len(overlap)==12 and max(overlap)<1e-9
    print('Exterior-power overlap',len(overlap),max(overlap))
    return data,mins


def basis(data):
    moments,examples = [],[]
    for r in read('basis1'):
        w = r['w']
        if r['s']:
            moments.append(r)
            p = data[(data.s==r['s'])&(data.w==w)]
            if len(p):
                assert max(abs(p.iloc[0]['mean']-r['mean']),abs(p.iloc[0]['var']-r['var']))<1e-8
            continue
        p = data[(data.s==1)&(data.w==w)]
        ev,od = r['sectors']
        g = math.log(ev['full']/od['full'])
        for b,(budget,k) in enumerate(zip(r['budget'],r['ranks'])):
            row = dict(w=w,b=b,budget=budget,rank=k,entries=k*r['per_rank'],
                       occupation=abs(1-p.iloc[b].ratio))
            if k:
                x,y = [z['by_rank'][str(k)] for z in [ev,od]]
                gap = math.log(x['root']/y['root'])
                lost = max(x['discarded'],y['discarded'])
                row.update(schmidt=abs(gap/g-1),gap=gap,lost=lost,bound=-math.log1p(-lost)/g)
            examples.append(row)
    compare = pd.DataFrame(examples)
    compare.to_csv(BASE/'analysis/schmidt.csv',index=False)
    print(compare[compare['rank'].between(1,6)].to_string(index=False))
    with (OUT/'schmidt.tex').open('w') as f:
        for r in compare[compare['rank'].between(1,6)].itertuples():
            def fmt(x):
                if x==0 or x>=.001:
                    return f'{x:.3g}'
                m,e = f'{x:.2e}'.split('e')
                return '$'+m+r'\times 10^{'+str(int(e))+'}$'
            print(f'{r.w} & {r.b} & {r.budget} & {r.rank} & {r.entries} & {fmt(r.occupation)} & {fmt(r.schmidt)}'+r'\\',file=f)
    return pd.DataFrame(moments)


def figures(data,mins,moments):
    iso = data[data.s==1]
    tab = mins[mins.s==1]
    fig,panels = plt.subplots(3,2,figsize=(7.25,6.75),layout='constrained')
    a,b,c,d,e,f = panels.flat
    for i,t in enumerate([1,5,10]):
        a.plot(tab.w,2*tab[f'b{t}']/tab.w,['o','s','^'][i],color=COLORS[i],label=f'{t}%')
    a.plot(tab.w,tab.m/tab.w,'k.',label=r'$\langle N\rangle/W$')
    a.axhline(MU,color='0.4',ls='--',label=r'$\mu$')
    a.set(xlabel='Strip width $W$',ylabel='Density',ylim=(0,.85))
    a.legend(ncol=3,frameon=False,loc='upper right')
    for i,w in enumerate([12,16,22,28]):
        v = iso[iso.w==w]
        for ax,k,y in [(b,'d','ratio'),(c,'x1','ratio'),(d,'x2','ratio'),
                       (e,'logloss','wg'),(f,'z','ratio')]:
            style = ['o','s','^','D'][i] if ax in (b,c,d) else ['o-','s--','^-.','D:'][i]
            ax.plot(v[k],v[y],style,color=COLORS[i],label=f'{w}')
    b.axvline(MU,ls='--',color='0.45')
    b.set(xlabel=r'Cap density $2b/W$',xlim=(-.015,.66))
    b.legend(title=r'$W$',frameon=False,ncol=2,loc='lower right')
    c.set(xlabel=r'$(2b-\mu W)/\sqrt{W\log W}$',xlim=(-.55,1.55))
    d.set(xlabel=r'$(2b-\langle N\rangle)/\sqrt{W}$',xlim=(-.85,2.65))
    e.set(xlabel=r'Even log-root loss $W\Delta_W$',ylabel=r'$W\gamma_b$')
    f.set(xlabel=r'Retained even sum $G_0^{(b)}(W)/G_0(W)$')
    for ax in [b,c,d,f]:
        ax.set(ylabel=r'Gap ratio $\gamma_b/\gamma$',ylim=(.15,1.05))
    for i,ax in enumerate(panels.flat):
        ax.grid(axis='y',alpha=.17)
        ax.set_title('('+chr(97+i)+') '+['First cap at each tolerance','Fixed-width spectra',
                     'Location bound','Single-cut fluctuations','Pressure loss and signed gap',
                     'Free ends at $M=W$'][i],loc='left',fontsize=9)
    fig.savefig(OUT/'caps.pdf',metadata={'CreationDate':None})
    plt.close(fig)
    fig,axes = plt.subplots(2,2,figsize=(7.15,4.4),layout='constrained')
    a,b,c,d = axes.flat
    for i,(s,p) in enumerate(moments.groupby('s')):
        a.semilogx(p.w,p.centered,'o-',color=COLORS[i],label=f'{s:g}')
        b.semilogx(p.w,p['var']/p.w,'o-',color=COLORS[i])
        b.axhline(p.var_limit.iloc[0],ls=':',color=COLORS[i])
    a.set(xlabel='$W$',ylabel=r'$\langle N\rangle-\mu W+(\log W)/(2\pi)$')
    a.legend(title='$S$',frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.28))
    b.set(xlabel='$W$',ylabel=r'$\mathrm{Var}\, N/W$')
    for i,(lab,fn) in enumerate([('1',lambda w:1),(r'$\log W$',math.log),
                                 (r'$\sqrt{W}$',math.sqrt),(r'$W^{2/3}$',lambda w:w**(2/3))]):
        p = iso[iso.b==iso.w.map(lambda w:min(int(fn(w)),w//2))]
        for ax,y in [(c,'wg'),(d,'w2g')]:
            ax.plot(p.w,p[y],['o-','s--','^-.','D:'][i],label=lab,color=COLORS[i])
    c.set(xlabel='$W$',ylabel=r'$W\gamma_b$')
    c.legend(frameon=False,ncol=2)
    d.set(xlabel='$W$',ylabel=r'$W^2\gamma_b$')
    for ax in axes.flat:
        ax.grid(axis='y',alpha=.2)
    fig.savefig(OUT/'growth.pdf',metadata={'CreationDate':None})
    q = iso[iso.w==28]
    print(q.iloc[:7].to_string(index=False))
    for t in [.75,.9,.95]:
        for col in ['x1','x2']:
            levels = []
            for w,p in iso[iso.w>=12].groupby('w'):
                j = np.flatnonzero(p.ratio.to_numpy()>=t)[0]
                assert j>0
                pair = p.iloc[j-1:j+1]
                levels.append(np.interp(t,pair.ratio,pair[col]))
            print(t,col,min(levels),max(levels))



def margins(data, mins):
    rows = []
    for r in mins.itertuples(index=False):
        p = data[(data.s == r.s) & (data.w == r.w)]
        q = p.iloc[-1]
        for tol, b in [('1%', r.b1), ('5%', r.b5), ('10%', r.b10)]:
            x = p[p.b == b].iloc[0]
            eta = float(tol[:-1]) / 100
            lo = float(x.lo / q.hi)
            hi = float(x.hi / q.lo)
            ratio = float(x.ratio)
            margin = min(abs(ratio - (1-eta)), abs(ratio - (1+eta)))
            half = (hi-lo) / 2
            rows.append(dict(s=r.s, w=r.w, tol=tol, b=int(b), ratio=ratio,
                             ratio_lo=lo, ratio_hi=hi, interval_half=half,
                             margin=margin, margin_over_half=(margin/half if half else float('inf')),
                             pass_interval=(lo >= 1-eta-1e-14 and hi <= 1+eta+1e-14)))
    df = pd.DataFrame(rows)
    df.to_csv(BASE/'analysis/cap_margins.csv', index=False)
    assert df['pass_interval'].all() and df.margin_over_half.min() > 1e6
    print('Margins', len(df), 'min margin/half', df.margin_over_half.min())
    return df


def gate():
    rows = read('exact_gate1')
    for v in rows:
        z = v['masses'][-1]
        for p,u in zip(v['masses'],v['omitted_bound']):
            assert p<=z<=p+u
    assert all(r['matches'] for r in rows)
    print('Integer gates',Counter(r['first'] for r in rows),max(r['max_rel'] for r in rows))


if __name__=='__main__':
    data,mins = calculate()
    figures(data,mins,basis(data))
    margins(data,mins)
    gate()
