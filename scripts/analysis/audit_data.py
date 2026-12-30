"""Cross-check the plotted observables directly against archived observations."""
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.linalg import eigvalsh_tridiagonal


base = Path(__file__).resolve().parents[2]/'dev_artifacts/physics'
analysis = base/'analysis'


def records(run, name='raw'):
    return [json.loads(line) for line in (base/run/(name+'.jsonl')).read_text().splitlines()]


def check(x, y, tol=1e-10):
    np.testing.assert_allclose(x, y, atol=tol, rtol=tol, equal_nan=False)


def gap(row):
    return math.log(row['even']['root']) - math.log(row['odd']['root'])


caps = pd.read_csv(analysis/'caps.csv').set_index(['s','w','b'])
mins = pd.read_csv(analysis/'cap_min.csv').set_index(['s','w'])
adjacent = pd.read_csv(analysis/'bridge.csv').set_index(['s','w','b'])
raw = {(r.get('s',1),r['w'],r['b']):r for run in ('cap2','cap3','cap4','aniso1','aniso2')
       for r in records(run) if r['status']=='completed'}
assert len(raw)==len(caps)==len(adjacent)==213 and len(mins)==25
assert records('cap1')[0]['status']=='failed'
for (s,w),tab in mins.iterrows():
    full = raw[s,w,w//2]
    mean,var = full['even']['moments']
    check([tab.m,tab.v],[mean,var])
    mu = .5-math.hypot(1,s)*math.atan(s)/(math.pi*s)
    passes = {1:[],5:[],10:[]}
    for b in range(w//2+1):
        r,c,h = raw[s,w,b],caps.loc[s,w,b],adjacent.loc[s,w,b]
        g = gap(r)
        ratio = g/gap(full)
        loss = math.log(full['even']['root'])-math.log(r['even']['root'])
        check([c.gap,c.ratio,c.logloss,c.wg,c.w2g,c.d,c.z,c.x1,c.x2],
              [g,ratio,loss,w*g,w*w*g,2*b/w,r['even']['square']/full['even']['square'],
               (2*b-mu*w)/math.sqrt(w*math.log(w)),(2*b-mean)/math.sqrt(w)])
        check([h.recovery,h.delta],[ratio,loss/w])
        if b:
            check(h.separation,1-raw[s,w,b-1]['odd']['root']/r['even']['root'])
        else:
            assert np.isnan(h.separation)
        for q in passes:
            lower,upper = c.lo/caps.loc[s,w,w//2].hi,c.hi/caps.loc[s,w,w//2].lo
            if abs(ratio-1)<=q/100:
                assert lower>=1-q/100 and upper<=1+q/100
                passes[q].append(b)
            else:
                assert upper<1-q/100 or lower>1+q/100
    assert all(min(passes[q])==tab['b'+str(q)] for q in passes)
print('Fig. 1, S7, S9: 213 caps, 639 decisions, 188 adjacent comparisons')

# Test the walk using its tridiagonal inverse, including both endpoints.
for r in records('width1','width'):
    w = r['width']
    t,a = math.tanh(r['x']),math.tanh(r['y'])
    diagonal = np.full(w,1+a*a)
    diagonal[[0,-1]]=1
    eig = eigvalsh_tridiagonal(diagonal,np.full(w-1,-a),select='i',select_range=(0,0))[0]
    check(r['level0'],math.log(eig/(t*(1-a*a))))
for r in records('tower1'):
    if r['kind']=='matrix_free' and r['b']==1:
        check(r['gaps'],np.log(r['even']['roots'][0]/np.array(r['odd']['roots'][:len(r['gaps'])])))
        if r['width']==64:
            check(np.round(np.array(r['gaps'][:3])/r['gaps'][0],3),[1,3.968,8.81])
for folder in ('','extension','recovery','recheck'):
    for r in records('critical1/'+folder):
        if r['status']=='completed':
            check(r['scaled'],gap(r)*r['width']**2,1e-8)
            if r['width']<=28:
                check(r['gamma'],caps.loc[1,r['width'],r['b']].gap,1e-9)
print('Fig. 2, S1: walk, odd eigenvalues and independent overlap')

for r in records('basis1'):
    w,s=r['w'],r['s']
    if s:
        check(r['centered'],r['mean']-r['mu']*w+math.log(w)/(2*math.pi))
        check(r['var_limit'],.5/(1+math.hypot(1,s)))
    else:
        for row in pd.read_csv(analysis/'schmidt.csv').query('w==@w').itertuples():
            assert row.entries<=row.budget
            if row.rank:
                even,odd = r['sectors']
                q=[f['by_rank'][str(row.rank)]['root'] for f in (even,odd)]
                check(row.schmidt,abs(math.log(q[0]/q[1])/math.log(even['full']/odd['full'])-1))
print('S3 and B.5: moments, variance and stored Schmidt factors')

profiles = {r['w']:r for r in records('profile1') if 'full_scaled' in r}
windows = {(r['w'],r['x']):r for r in records('window1')}
for w,p in profiles.items():
    mid = p['profiles'][1]
    for k in ('0','1'):
        for x in (-1,0,1):
            r = windows[w,x]
            check(r['beta'],math.asinh(1)/2+x/w**2)
            check(r['t'],math.tanh(r['beta']))
            assert r['m']==w*w//8
        r=windows[w,0]
        assert p['full_scaled']<=r['t']*w*math.exp(-r['gamma']*r['m'])+1e-12
        if w==56 and k=='1':
            check(round(mid[k][27]/mid['exact'][27],2),4.14)
            check(round(sum(mid[k])/sum(mid['exact']),2),3.04)
            check(round(r[k]/p['full_scaled'],-2),8600)
            for x,value in [(-1,.61),(1,1.64)]:
                other=windows[w,x]
                check(round(other[k]*r['t']/(other['t']*r[k]),2),value)
count=0
for r in records('endpoints1'):
    w,b=r['w'],r['b']
    for d in r['data']:
        count+=1
        assert d['M']==d['u']*w*w
        q=np.arange(1,65)*np.pi
        a=math.sqrt(2)-1
        check(d['limit'],2*np.sum(np.sin(q*d['x'])*np.sin(q*d['y'])*np.exp(-d['u']*q*q*a/(1-a)**2)))
        if d['x']==d['y']==.5 and d['u']==.125 and b<2:
            check(d['scaled'],windows[w,0][str(b)])
assert count==336
print('S2, S4, S8: profiles, 18 temperature records, 336 heat-kernel values')

decay = pd.read_csv(analysis/'decay.csv')
strip = {(r['shape'],r['beta'],r['b']):r for r in records('decay1','strip')}
for (shape,beta,b),q in decay.groupby(['shape','beta','b']):
    full=strip[shape,beta,4]
    row=strip[shape,beta,b]
    assert list(q.M)==sorted(decay.M.unique())
    check(q.logbias,np.subtract(row['logtau'],full['logtau']))
    check(q['shift'],math.log(row['even'][1]/row['odd'][1])-full['rate'])
print('S5 and Table S1: geometry, signed shifts and log ratios',len(decay))
for _,rows in decay.groupby(['shape','beta','M']):
    best=rows.loc[np.abs(np.expm1(rows.logbias))<=.05,'b'].min()
    assert (rows.minimum==best).all()
with localcontext() as ctx:
    ctx.prec=72
    cylinder=records('cylinder1')
    assert len(cylinder)==21
    for row in cylinder:
        parent,*odd=row['blocks']
        assert len(odd)==2
        for j,block in enumerate(odd):
            val=(Decimal(parent['root'])/Decimal(block['root'])).ln()
            assert abs(val-Decimal(row['gaps'][j]))<Decimal('1e-48')
            weight=Decimal(block['overlap'])/Decimal(parent['overlap'])
            check(float(weight),float(row['weights'][j]))
        check(float(row['scaled_first']),float(row['gaps'][1])*row['w']**2*(1-a)**2/(4*np.pi**2*a))
print('Table S2: 63 cylinder blocks')

pressure=pd.read_csv(analysis/'pressure.csv')
assert len(pressure)==303 and pressure.density.is_monotonic_increasing
assert np.isnan(pressure.gain[0]) and pressure.pressure[0]==pressure.density[0]==0
for d,p,h in pressure.iloc[1:].itertuples(index=False):
    w=-math.asinh(1)-h
    def energy(k):
        return math.acosh(max(1,math.sqrt(2)*math.cosh(w)+math.sinh(w)*math.cos(k)))
    val=quad(energy,0,math.pi,epsabs=1e-12,epsrel=1e-12,points=[h] if h else None)[0]
    check(p,.5*(w+math.log(1-a*a)+val/math.pi)+h*d,1e-9)
    if h>0:
        def slope(k):
            q=2*math.sin(k/2)**2
            return -(math.sinh(h)+math.cosh(w)*q)/math.sinh(energy(k))
        integral,error=quad(slope,0,math.pi,points=[h],epsabs=1e-12,epsrel=1e-12)
        assert error<1e-10
        check(d,.5+integral/(2*math.pi),1e-10)
check(round(pressure.pressure.max(),6),.048322)
print('S6: pressure origin, quadrature and saturation',len(pressure))
