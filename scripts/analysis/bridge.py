"""Deterministic checks of the lower odd space, independent of the solver."""
from pathlib import Path
from hashlib import sha256
import json
import sys

import numpy as np
import pandas as pd


def dense_check(w, s, b, row):
    # On a path a transverse edge is present iff the left prefix has odd charge.
    a = s/(1+np.hypot(1,s))
    t = (1-a)/(1+a)
    masks = np.arange(2**w)
    size = np.array([int(i).bit_count() for i in masks])
    length = np.array([sum((int(i) % (1 << j)).bit_count() % 2
                           for j in range(1,w)) for i in masks])
    even,odd = [masks[(size % 2 == r) & (size <= 2*b+r)] for r in (0,1)]
    def transfer(m):
        return t**((size[m,None]+size[m])/2)*a**length[m[:,None]^m]
    vals,vectors = np.linalg.eigh(transfer(even))
    root,p = vals[-1],vectors[:,-1]
    A = transfer(odd)/root
    k = t*a**np.abs(np.subtract.outer(np.arange(w),np.arange(w)))
    omega = np.triu(k,1)-np.tril(k,-1)
    # Column i is c_i p or iota_i p in the odd space, with exterior ordering.
    def apply(v, create):
        mat = np.zeros((len(odd),w))
        for i in range(w):
            select = ((even >> i) & 1) == (0 if create else 1)
            old = even[select]
            sign = (-1.)**size[old % (1 << i)]
            mat[np.searchsorted(odd,old^(1 << i)),i] = sign*v[select]
        return mat
    f,h = apply(p,True),apply(p,False)
    fp = apply(p*(size[even] <= 2*b-2),True)
    q = (size[odd]<=2*b-1)
    # For site basis vector x, z(x)=Omega^T x.
    err1 = abs(h-q[:,None]*(A@(q[:,None]*h)@k)-fp@omega.T).max()
    err2 = abs(A@(f-h@omega.T)-f@k).max()
    err3 = max(abs(np.log(root/row['even']['root'])),
               abs(np.log(root*np.linalg.eigvalsh(A)[-1]/row['odd']['root'])))
    assert np.isfinite([err1,err2,err3]).all() and max(err1,err2,err3)<1e-10
    return (s,w,b,err1,err2,err3)


def calculate(base,smoke=False):
    obs = {}
    for folder in ('cap2','cap3','cap4','aniso1','aniso2'):
        raw = (base/folder/'raw.jsonl').read_bytes()
        assert sha256(raw).hexdigest()==json.loads((base/folder/'runtime.json').read_text())['sha256']
        for r in map(json.loads,raw.splitlines()):
            key = (float(r.get('s',1)),r['w'],r['b'])
            assert r['status']=='completed' and key not in obs
            obs[key]=r
    assert len(obs)==213
    checks,rows = [],[]
    for (s,w,b),r in sorted(obs.items()):
        if (s,w)==(1,4) or (not smoke and w in (4,8)):
            checks.append(dense_check(w,s,b,r))
        full = obs[s,w,w//2]
        loss = np.log(full['even']['root']/r['even']['root'])
        ratio = obs[s,w,b-1]['odd']['root']/r['even']['root'] if b else np.nan
        rows.append((s,w,b,loss,loss/w,ratio,1-ratio,r['gap']/full['gap']))
    assert len(checks)==(3 if smoke else 24)
    audit = pd.DataFrame(checks,columns='s w b contraction creation logroot'.split())
    table = pd.DataFrame(rows,columns='s w b loss delta R separation recovery'.split())
    assert np.isfinite(table[table.b>0]).all().all()
    return audit,table


if __name__=='__main__':
    base = Path('dev_artifacts/physics')
    audit,table = calculate(base,'--smoke' in sys.argv)
    print(len(audit),'dense checks, maximum errors',audit.iloc[:,3:].max().to_dict())
    if '--smoke' not in sys.argv:
        out=base/'analysis'
        out.mkdir(exist_ok=True)
        audit.to_csv(out/'projected.csv',index=False,float_format='%.9g')
        table.to_csv(out/'bridge.csv',index=False,float_format='%.12g',na_rep='NA')
        print('positive levels',len(table[table.b>0]),'of',len(table))
        print(table[(table.s==1)&(table.w==28)].to_string(index=False))
