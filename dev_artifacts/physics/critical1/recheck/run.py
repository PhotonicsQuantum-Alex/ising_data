"""Extend frozen critical1 raw sweep, keeping original source and results immutable."""
import sys, os, subprocess, time, json, resource, traceback
from pathlib import Path
folder=Path(__file__).resolve().parent
src=folder.parents[3]/'scripts/analysis'
sys.path.insert(0,str(src))
import critical_check as cc
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh
import itertools
t=a=cc.t
def block(w,k):
    pts=np.asarray(list(itertools.combinations(range(w),k)),dtype=np.int64)
    masks=(1<<pts.astype(object)).sum(axis=1)
    order=masks.argsort()
    return masks[order],pts[order]

def pair_matrix(lo,hi,pts):
    # L=exp(Omega wedge); generate its degree-two increment only.
    data=[]; inds=[]
    for i,j in itertools.combinations(range(pts.shape[1]),2):
        p,q=pts[:,i],pts[:,j]
        data.append((-1)**(i+j-1)*t*a**(q-p))
        inds.append(np.searchsorted(lo,hi^(1<<p.astype(object))^(1<<q.astype(object))))
    return csr_matrix((np.stack(data,1).ravel(),np.stack(inds,1).ravel(),
                       np.arange(len(hi)+1)*len(data)),shape=(len(hi),len(lo)))

def compound(w,masks,k):
    # K=F diag(t,t(1-a^2),...) F^T with F_ij=a^(i-j) below the diagonal.
    # F is the ascending sequence of adjacent shears. Exterior powers
    # transfer an occupied bit only into its vacant neighbor, sign +1.
    moves=[]
    for i in range(w-1):
        src=np.flatnonzero(((masks>>i)&3)==1)
        dst=np.searchsorted(masks,masks[src]+(1<<i))
        moves.append((src,dst))
    diag=t**k*(1-a*a)**(k-(masks&1).astype(int))
    def apply(x):
        y=x.copy()
        for src,dst in reversed(moves):
            y[src]+=a*y[dst]
        y*=diag
        for src,dst in moves:
            y[dst]+=a*y[src]
        return y
    return apply

def solve(w,b,r):
    sizes=[]; ops=[]; pairs=[]; sets=[]
    for k in range(r,min(w,r+2*b)+1,2):
        m,pts=block(w,k)
        if sizes:
            pairs.append(pair_matrix(sets[-1],m,pts))
        sets.append(m); sizes.append(len(m)); ops.append(compound(w,m,k))
    splits=np.cumsum(sizes)[:-1]
    adj=[p.T.tocsr() for p in pairs]
    calls=0
    def mv(x):
        nonlocal calls
        calls+=1
        parts=np.split(x,splits)
        z=[v.copy() for v in parts]
        for j,y in enumerate(parts):
            for l in range(j-1,-1,-1):
                y=(adj[l]@y)/(j-l)
                z[l]+=y
        parts=[op(v) for op,v in zip(ops,z)]
        z=[v.copy() for v in parts]
        for j,y in enumerate(parts):
            for l in range(j,len(pairs)):
                y=(pairs[l]@y)/(l-j+1)
                z[l+1]+=y
        return np.concatenate(z)
    n=sum(sizes)
    op=LinearOperator((n,n),matvec=mv,dtype=np.float64)
    eig,v=eigsh(op,k=1,which='LA',v0=np.ones(n),tol=1e-12)
    val=eig[0]; v=v[:,0]*np.sign(v[0,0]); y=mv(v)
    res=np.linalg.norm(y-val*v)/val
    row=dict(root=val,dimension=n,calls=calls,residual=res,min_component=v.min(),
             collatz=[(y/v).min(),(y/v).max()] if v.min()>0 else None)
    if w<=8:
        trans=np.zeros(1<<w); trans[0]=1
        for j in range(w-1):
            trans+=a*trans[np.arange(1<<w)^(3<<j)]
        mm=np.concatenate(sets).astype(int); d=np.array([t**(int(i).bit_count()/2) for i in mm])
        dense=d[:,None]*trans[mm[:,None]^mm]*d[None,:]
        row['dense']=np.linalg.eigvalsh(dense)[-1]
        row['dense_error']=abs(row['dense']/val-1)
    return row


cases=json.loads((folder/'design.json').read_text())['cases']
out=Path(sys.argv[1]) if len(sys.argv)>1 else folder
out.mkdir(exist_ok=True,parents=True)
files=[folder/'design.json',Path(__file__).resolve(),src/'critical_check.py']
info=dict(start=time.time(),command=[sys.executable,*sys.argv],python=sys.version,
          numpy=cc.np.__version__,scipy=cc.scipy.__version__,platform=cc.platform.platform(),
          git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=folder,text=True).strip(),
          fingerprints={p.name:cc.digest(p) for p in files},threads=1)
with (out/'raw.jsonl').open('x') as f:
    for w,b in cases:
        item=dict(width=w,b=b,**cc.controls(w),cpu_start=time.process_time())
        try:
            if time.process_time()>85:
                item.update(status='skipped',reason='CPU budget')
            else:
                ev=item['even']=solve(w,b,0)
                od=item['odd']=solve(w,b,1)
                gamma=cc.np.log(ev['root']/od['root'])
                item.update(gamma=gamma,scaled=gamma*w*w,status='completed')
                if max(ev.get('dense_error',0),od.get('dense_error',0))>1e-10:
                    raise ArithmeticError('dense root mismatch')
                if max(ev['residual'],od['residual'])>1e-10:
                    raise ArithmeticError('residual')
        except Exception:
            item.update(status='failed',reason=traceback.format_exc())
        item['cpu_end']=time.process_time()
        print(json.dumps(item),file=f,flush=True)
        print(w,b,item['status'],item.get('scaled'),item['cpu_end'],flush=True)
info.update(end=time.time(),cpu=time.process_time(),peak_KiB=resource.getrusage(0).ru_maxrss,
            sha256=cc.digest(out/'raw.jsonl'))
with (out/'runtime.json').open('x') as f:
    json.dump(info,f,indent=2)
