"""Critical path. Polar cut statistics and a one-cut Schmidt comparison."""
from pathlib import Path
import hashlib
import json
import math
import platform
import resource
import subprocess
import sys
import time
import traceback

import numpy as np
import scipy
from scipy.linalg import polar, svd
from scipy.sparse.linalg import LinearOperator, eigsh

BASE = Path(__file__).resolve().parents[2]/'dev_artifacts/physics'
SPEC = BASE/'basis_spec.json'
CFG = json.loads(SPEC.read_text())


def masks(w):
    return np.array([i.bit_count() for i in range(1 << w)])


def polar_check(w,s):
    c = math.hypot(1,s)
    a, t = s/(1+c), 1/(s+c)
    b = np.diag(np.full(w, s*c))
    b[0,0] = b[-1,-1] = s*(c+1)/2
    b -= np.eye(w,k=-1)*(c+1)*s/2 + np.eye(w,k=1)*(c-1)*s/2
    u = polar(b)[0]
    mean = (w-np.trace(u))/2
    var = (w-np.sum(u.T*u))/4
    mu = 0.5-c*math.atan(s)/(math.pi*s)
    result = dict(mean=mean,var=var,mu=mu,centered=mean-w*mu+math.log(w)/(2*math.pi),
                  var_limit=1/(2*(c+1)))
    if w<=8:
        # Explicit edge subsets, no prefix or Gaussian basis.
        edge = np.arange(1 << (w-1))
        coeff = np.zeros(1 << w)
        coeff[edge ^ (edge << 1)] = a**masks(w-1)
        n = masks(w)
        eig = []
        for r in range(2):
            idx = np.where(n%2==r)[0]
            d = t**(n[idx]*.5)
            ev,x = np.linalg.eigh(d[:,None]*coeff[np.bitwise_xor.outer(idx,idx)]*d[None,:])
            eig.append(ev[-1])
            if not r:
                m = n[idx] @ x[:,-1]**2
                result['moment_error'] = max(abs(m-mean),abs(var-(n[idx]-m)**2 @ x[:,-1]**2))
        j = np.eye(w)*(1+s*s)-(np.eye(w,k=1)+np.eye(w,k=-1))*s*s/2
        j[0,0] -= s*s/2
        j[-1,-1] -= a*a*s*s/2
        result['gap_error'] = abs(math.log(eig[0]/eig[1])-np.arccosh(np.linalg.eigvalsh(j)[0]))
        assert max(result['moment_error'],result['gap_error'])<1e-9
    return result


def compressed(w,r,ranks,expected):
    t = math.sqrt(2)-1
    n = masks(w)
    d = t**(n*.5)*(n%2==r)
    def apply(x):
        z = x*d
        for j in range(w-1):
            p = z.reshape(-1,4,1 << j)
            z = (p+t*p[:,::-1,:]).ravel()
        return z*d
    op = LinearOperator((len(d),len(d)),matvec=apply,dtype=float)
    ev,x = eigsh(op,k=1,which='LA',v0=d,tol=1e-13)
    root = float(ev[0])
    x = x[:,0]
    residual = np.linalg.norm(apply(x)-root*x)/root
    assert max(residual,abs(root-expected)) < 1e-9
    side = 1 << (w//2)
    parity = masks(w//2)%2
    assert np.linalg.norm(x[n%2!=r])<1e-11
    blocks = []
    for h in range(2):
        loc = np.ix_(parity==h,parity==(r^h))
        blocks.append((loc,*svd(x.reshape(side,side)[loc],full_matrices=False)))
    order = np.argsort(-np.concatenate([b[2] for b in blocks]),kind='stable')
    ans = {}
    for rank in sorted(set(ranks)-{0}):
        approx = np.zeros((side,side))
        lost = 0.
        for h,(loc,u,s,v) in enumerate(blocks):
            k = int(np.sum(order[:rank]//len(s)==h))
            approx[loc] = (u[:,:k]*s[:k]) @ v[:k,:]
            lost += sum(s[k:]**2)
        y = approx.ravel()
        rq = float(y @ apply(y)/(y @ y))
        assert abs(np.linalg.norm(x-y)**2-lost)<1e-10
        assert 1-lost-1e-10 <= rq/root <= 1+1e-10
        ans[rank] = dict(root=rq,discarded=lost)
    return dict(full=root,residual=residual,by_rank=ans)


def compression(w,raw):
    size = 1 << (w//2)
    budget = [sum(math.comb(w,k) for k in range(min(w,2*b+1)+1)) for b in range(w//2+1)]
    per = 2*(2*size+1)
    ranks = [min(size,m//per) for m in budget]
    full = raw[w,w//2]
    sectors = [compressed(w,r,ranks,full[name]['root']) for r,name in enumerate(('even','odd'))]
    return dict(budget=budget,per_rank=per,ranks=ranks,sectors=sectors)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(out):
    out.mkdir(parents=True)
    start = time.time()
    cap = BASE/'cap2/raw.jsonl'
    raw = {(v['w'],v['b']):v for v in map(json.loads,cap.read_text().splitlines())}
    jobs = [(w,s) for w in CFG['moment_widths'] for s in CFG['anisotropy']]
    jobs += [(w,None) for w in CFG['compression_widths']]
    info = dict(run_id=out.name,start=start,command=sys.argv,python=sys.version,
                numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
                git=(subprocess.check_output(['git','rev-parse','HEAD'],cwd=BASE,text=True).strip()
                     if (BASE.parents[1]/'.git').exists() else 'source archive'),
                fingerprints={p.name:digest(p) for p in [Path(__file__),SPEC,cap]},
                scheduled=len(jobs),completed=0,failed=0)
    try:
        with (out/'raw.jsonl').open('x') as rows:
            for w,s in jobs:
                row = dict(w=w,s=s)
                try:
                    if time.time()-start>CFG['timeout_seconds']:
                        raise TimeoutError
                    row.update(polar_check(w,s) if s else compression(w,raw))
                    row.update(status='completed')
                    info['completed'] += 1
                except Exception:
                    row.update(status='failed',reason=traceback.format_exc())
                    info['failed'] += 1
                    raise
                finally:
                    print(json.dumps(row),file=rows,flush=True)
                    print(w,s,row['status'],time.time()-start,flush=True)
    finally:
        info.update(end=time.time(),cpu=time.process_time(),
                    peak_kib=resource.getrusage(0).ru_maxrss,sha256=digest(out/'raw.jsonl'))
        (out/'runtime.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
