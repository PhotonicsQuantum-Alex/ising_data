"""Critical path gaps via exterior powers. Pass a fresh output directory for replay."""
import os
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import hashlib, itertools, json, platform, resource, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

root=Path(__file__).resolve().parents[2]
base=root/'dev_artifacts/physics/critical1'
a=t=np.sqrt(2.)-1

def block(w,k):
    pts=np.asarray(list(itertools.combinations(range(w),k)),dtype=np.int64)
    masks=(1<<pts).sum(axis=1)
    order=masks.argsort()
    return masks[order],pts[order]

def pair_matrix(lo,hi,pts):
    # L=exp(Omega wedge); generate its degree-two increment only.
    data=[]; inds=[]
    for i,j in itertools.combinations(range(pts.shape[1]),2):
        p,q=pts[:,i],pts[:,j]
        data.append((-1)**(i+j-1)*t*a**(q-p))
        inds.append(np.searchsorted(lo,hi^(1<<p)^(1<<q)))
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
    diag=t**k*(1-a*a)**(k-(masks&1))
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
        mm=np.concatenate(sets); d=np.array([t**(int(i).bit_count()/2) for i in mm])
        dense=d[:,None]*trans[mm[:,None]^mm]*d[None,:]
        row['dense']=np.linalg.eigvalsh(dense)[-1]
        row['dense_error']=abs(row['dense']/val-1)
    return row

def controls(w):
    J=np.eye(w)*2-np.eye(w,k=1)/2-np.eye(w,k=-1)/2
    J[0,0]-=.5; J[-1,-1]-=.5*a*a
    K=t*a**np.abs(np.subtract.outer(np.arange(w),np.arange(w)))
    return dict(full=np.arccosh(np.linalg.eigvalsh(J)[0]),
                level0=-np.log(np.linalg.eigvalsh(K)[-1]))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    cfg=json.loads((base/'design.json').read_text())
    out=Path(sys.argv[1]) if len(sys.argv)>1 else base
    out.mkdir(exist_ok=True,parents=True)
    inp=[Path(__file__).resolve(),base/'design.json']
    info=dict(start=time.time(),command=[sys.executable,*sys.argv],python=sys.version,
              numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
              git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
              fingerprints={str(p.relative_to(root)):digest(p) for p in inp},threads=1)
    rows=out/'raw.jsonl'
    with rows.open('x') as f:
        for w in cfg['widths']:
            for b in cfg['levels']:
                item=dict(width=w,b=b,**controls(w),cpu_start=time.process_time())
                try:
                    if time.process_time()>145:
                        item.update(status='skipped',reason='CPU budget')
                    else:
                        ev=item['even']=solve(w,b,0)
                        od=item['odd']=solve(w,b,1)
                        gap=np.log(ev['root']/od['root'])
                        item.update(gamma=gap,scaled=gap*w*w,status='completed')
                        if any(x.get('dense_error',0)>1e-10 or x['residual']>1e-10 for x in (ev,od)):
                            raise ArithmeticError('pilot or residual threshold')
                except Exception:
                    item.update(status='failed',reason=traceback.format_exc())
                item['cpu_end']=time.process_time()
                print(json.dumps(item),file=f,flush=True)
                print(w,b,item['status'],item.get('scaled'),item['cpu_end'],flush=True)
                if w<=8 and item['status']!='completed':
                    raise RuntimeError(item)
    info.update(end=time.time(),cpu=time.process_time(),peak_KiB=resource.getrusage(0).ru_maxrss,
                sha256=digest(rows))
    with (out/'runtime.json').open('x') as f:
        json.dump(info,f,indent=2)
if __name__=='__main__':
    main()
