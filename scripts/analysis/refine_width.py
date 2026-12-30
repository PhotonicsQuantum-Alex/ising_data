"""Direct high-precision mask transfer for the unresolved double precision differences."""
from decimal import Decimal as D, getcontext
from pathlib import Path
import sys,json,time,resource
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from width import base

def weight(x):
    p=(D(2)*D(str(x))).exp()
    return (p-1)/(p+1)


def root(w,t,a,r,b):
    mask=np.arange(1<<w)
    idx=np.array([m for m in mask if int(m).bit_count()%2==r and int(m).bit_count()<=2*b+r])
    d=np.array([t.sqrt()**int(m).bit_count() for m in idx])
    # Similarity transform puts all longitudinal weights on the input.
    factors=d*d
    v=np.full(len(idx),D(1),dtype=object)
    other=[mask^(3<<j) for j in range(w-1)]
    for i in range(4000):
        x=np.full(len(mask),D(0),dtype=object)
        x[idx]=v*factors
        for perm in other:
            x=x+a*x[perm]
        y=x[idx]
        q=y/v
        lo,hi=min(q),max(q)
        if hi-lo<D('1e-32')*lo:
            return (hi+lo)/2,i+1
        v=y/y[0]
    raise ArithmeticError('no convergence')


def check(job):
    getcontext().prec=55
    w,x,y,b=job
    t,a=weight(x),weight(y)
    roots=[root(w,t,a,r,c) for c in [w//2,b] for r in [0,1]]
    log=[z.ln() for z,_ in roots]
    diff=log[0]-log[1]-log[2]+log[3]
    return dict(w=w,x=x,y=y,b=b,roots=[str(z) for z,_ in roots],
                iters=[i for _,i in roots],diff=str(diff))


if __name__=='__main__':
    start=time.time()
    out=base/sys.argv[1]
    out.mkdir(exist_ok=False)
    jobs=[(d['width'],d['x'],d['y'],b) for d in map(json.loads,(base/'width1/angular.jsonl').read_text().splitlines())
          for b,v in enumerate(d['rates'][:-1]) if abs(v-d['rates'][-1])<=1.e-12]
    assert len(jobs)==6
    with (out/'raw.jsonl').open('x') as f:
        first=check(jobs[0])
        print(json.dumps(first),file=f,flush=True)
        assert D(first['diff'])>0
        with ProcessPoolExecutor(max_workers=5) as pool:
            for row in pool.map(check,jobs[1:]):
                print(json.dumps(row),file=f,flush=True)
    u=[resource.getrusage(x) for x in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN]]
    (out/'runtime.json').write_text(json.dumps(dict(start=start,end=time.time(),cpu=sum(x.ru_utime+x.ru_stime for x in u),
                                                    peak_process_KiB=max(x.ru_maxrss for x in u))))
