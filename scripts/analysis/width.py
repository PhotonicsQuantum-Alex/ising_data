"""Finite width Jacobi spectra and independent mask restrictions."""
import json, time, resource, sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh_tridiagonal

base = Path(__file__).resolve().parents[2]/'dev_artifacts/physics'
cfg = json.loads((base/'width_design.json').read_text())


def first(d,e):
    return eigvalsh_tridiagonal(d,np.full(len(d)-1,e),select='i',select_range=(0,0))[0]


def jacobi(w,x,y):
    t,a=np.tanh([x,y])
    h=-.5*np.log(t)
    c,s=np.cosh(h),np.sinh(h)
    C,S=np.cosh(2*y),np.sinh(2*y)
    d=np.full(w,C*(c*c+s*s))
    d[0]-=(C-1)*c*c
    d[-1]-=(C-1)*s*s
    val=first(d,-S*c*s)
    diag=np.full(w,1+a*a)
    diag[[0,-1]]=1
    return dict(width=w,x=x,y=y,alpha=val,gamma=np.arccosh(val) if val>1+1.e-13 else None,
                level0=np.log(first(diag,-a)/(t*(1-a*a))))


def full(w,x,y):
    t,a=np.tanh([x,y])
    z=np.arange(1<<w)
    wt=np.array([int(i).bit_count() for i in z])
    transverse=np.zeros(len(z))
    transverse[0]=1.
    for i in range(w-1):
        transverse+=a*transverse[z^(3<<i)]
    d=jacobi(w,x,y)
    results=[]
    for b in range(w//2+1):
        roots=[]
        for r in [0,1]:
            masks=z[(wt%2==r)&(wt<=r+2*b)]
            h=t**(.5*wt[masks])
            M=transverse[masks[:,None]^masks]*h[:,None]*h
            roots.append(np.linalg.eigvalsh(M)[-1])
        results.append(np.log(roots[0]/roots[1]))
    return dict(**d,rates=results)


if __name__=='__main__':
    out=base/sys.argv[1]
    out.mkdir(exist_ok=False)
    start=time.time()
    with (out/'pilot.jsonl').open('x') as f:
        for w in range(2,7):
            for x,y in [(.24,.24),(.19,.42)]:
                d=full(w,x,y)
                print(json.dumps(d),file=f)
                assert abs(d['rates'][-1]-d['gamma'])<1e-10 and abs(d['rates'][0]-d['level0'])<1e-12
    with (out/'angular.jsonl').open('x') as f:
        for w in range(2,11):
            for x in [.15,.35,.5,.7]:
                for y in [.12,.4,.75]:
                    print(json.dumps(full(w,x,y)),file=f)
    with (out/'width.jsonl').open('x') as f:
        for w in cfg['widths']:
            for beta in cfg['betas']:
                print(json.dumps(jacobi(w,beta,beta)),file=f)
    u=resource.getrusage(resource.RUSAGE_SELF)
    (out/'runtime.json').write_text(json.dumps(dict(start=start,end=time.time(),cpu=u.ru_utime+u.ru_stime,
                                                     peak_process_KiB=u.ru_maxrss)))
