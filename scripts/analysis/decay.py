"""Positive strip transfer, checks of asymptotic coefficients and signed references."""
import json, sys, subprocess, time, resource, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from run_response import base, grid, transfer, slab_graph, slab_reference
from functools import lru_cache

design = json.loads((base/'strip_design.json').read_text())


def section(a,b):
    n = a*b
    edges = [(i,j) for i in range(n) for j in range(i+1,n)
             if (j==i+1 and i//a==j//a) or j==i+a]
    return n,edges


def coefficients(n,edges,parity,b):
    adj = np.zeros((n,n))
    for i,j in edges:
        adj[i,j]=adj[j,i]=1
    @lru_cache(None)
    def count(mask):
        if mask==0:
            return 1
        i = (mask & -mask).bit_length()-1
        return sum(count(mask ^ (1<<i) ^ (1<<int(j))) for j in np.flatnonzero(adj[i]) if mask>>int(j)&1)
    v = np.abs(np.linalg.eigh(adj)[1][:,-1])
    coeff = 0
    for a in range(1<<n):
        if a.bit_count()==parity+2*b+2:
            amp = sum(v[i]*count(a^(1<<i)) for i in range(n) if a>>i&1) if parity else count(a)
            coeff += amp**2
    return float(coeff)


def strip(shape,beta):
    n,edges = section(*shape)
    t = np.tanh(beta)
    masks = np.arange(1<<n)
    wt = np.array([int(m).bit_count() for m in masks])
    c = np.zeros(len(masks))
    c[0]=1
    for i,j in edges:
        c += t*c[masks^(1<<i)^(1<<j)]
    for b in range(n//2+1):
        start = time.perf_counter()
        values = []
        for r in (0,1):
            m = masks[(wt%2==r)&(wt<=r+2*b)]
            fac = t**(wt[m]/2)
            v = fac*c[m^r]
            T = fac[:,None]*c[m[:,None]^m]*fac
            eig,U = np.linalg.eigh(T)
            lead = eig[-1]
            w = (U.T@v)**2
            logs = [float((d-1)*np.log(lead)+np.log(w@((eig/lead)**(d-1)))) for d in design['separations']]
            values.append((len(m),float(lead),logs))
        elapsed = time.perf_counter()-start
        yield dict(shape='x'.join(map(str,shape)),beta=beta,b=b,elapsed=elapsed,
                   c0=coefficients(n,edges,0,b),c1=coefficients(n,edges,1,b),
                   even=values[0],odd=values[1],rate=float(np.log(values[0][1]/values[1][1])),
                   logtau=list(np.subtract(values[1][2],values[0][2])))


def spin_check(beta):
    n,edges = section(*design['pilot'])
    z = 1-2*((np.arange(1<<n)[:,None]>>np.arange(n))&1)
    h = sum(z[:,i]*z[:,j] for i,j in edges)
    v = np.exp(beta*h/2)
    t = np.exp(beta*(z@z.T+(h[:,None]+h)/2))
    even = np.linalg.eigvalsh(t)
    return float(np.log(even[-1]/even[-2])),float((v*z[:,0])@np.linalg.matrix_power(t,8)@(v*z[:,0])/(v@np.linalg.matrix_power(t,8)@v))


def high_precision(job):
    size,seed,beta,tau = job
    u,v,J = grid(size,True,seed) if size else slab_graph(True,seed)
    n,w = (size*size,size) if size else (96,12)
    data = f'{n} {w} {len(u)} {beta}\n'+''.join(f'{i} {j} {x}\n' for i,j,x in zip(u,v,J))
    val = subprocess.check_output([str(base/sys.argv[1]/'reverse')],input=data,text=True).strip()
    return dict(size=size,seed=seed,beta=beta,truth=tau,quad=val,relative=abs(float(val)/tau-1))


def cases():
    for name in ['current_grid1','slab_test1']:
        groups = {}
        for d in map(json.loads,(base/name/'raw.jsonl').read_text().splitlines()):
            if d['ensemble']!='signed':
                continue
            L,s,beta = d['size'],d['seed'],d['beta']
            u,v,J = grid(L,True,s) if L else slab_graph(True,s)
            pos = transfer(L,u,v,abs(J),beta) if L else slab_reference(u,v,abs(J),beta)
            groups.setdefault((L,beta),[]).append((s,d['truth'],abs(d['cut1']/d['truth']-1),abs(d['truth']/pos)))
        for (L,beta),g in groups.items():
            for s,tau,_,_ in set([min(g,key=lambda r:abs(r[1])), max(g,key=lambda r:r[2]),min(g,key=lambda r:r[3])]):
                yield L,s,beta,tau


if __name__=='__main__':
    out = base/sys.argv[1]
    out.mkdir(exist_ok=False)
    start = time.time()
    subprocess.run(['g++','-std=c++17','-O3','scripts/analysis/reverse_reference.cpp','-lquadmath','-o',str(out/'reverse')],check=True)
    with (out/'pilot.jsonl').open('x') as f:
        for beta in design['betas']:
            a = list(strip(design['pilot'],beta))[-1]
            r,x = spin_check(beta)
            print(json.dumps(dict(**a,spin_rate=r,spin_tau=x)),file=f)
            assert abs(r-a['rate']) < 1e-12 and abs(x/np.exp(a['logtau'][0])-1)<1e-9
    with (out/'strip.jsonl').open('x') as f:
        for shape in design['cross_sections']:
            for beta in design['betas']:
                for row in strip(shape,beta):
                    print(json.dumps(row),file=f)
    with (out/'precision.jsonl').open('x') as f, ProcessPoolExecutor(max_workers=10) as pool:
        for row in pool.map(high_precision,sorted(cases())):
            print(json.dumps(row),file=f,flush=True)
    usage = [resource.getrusage(who) for who in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN]]
    (out/'runtime.json').write_text(json.dumps(dict(start=start,end=time.time(),cpu=sum(x.ru_utime+x.ru_stime for x in usage),
                        peak_process_KiB=max(x.ru_maxrss for x in usage))))
