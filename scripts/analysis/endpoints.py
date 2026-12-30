"""Finite-width critical correlators by direct normalized transfer powers."""
import critical_check as cc
from critical_check import block,compound,pair_matrix
from tower_check import dense
from scipy.sparse.linalg import LinearOperator
from pathlib import Path
import numpy as np
import scipy
import json,time,resource,sys,traceback,platform,subprocess

def transfer(w,b,r):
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
    return op

def compute(w,b,cfg,check=False):
    build=dense if check else transfer
    A,B=[build(w,b,r) for r in (0,1)]
    src=[w//2-1,w//4-1]
    if check: # dense enumeration is sorted by integer mask, not by degree
        masks=[i for i in range(1<<w) if i.bit_count()%2 and i.bit_count()<=2*b+1]
        src=[masks.index(1<<s) for s in src]
    v=np.zeros(A.shape[0]); v[0]=1
    z=np.zeros((2,B.shape[0])); z[0,src[0]]=z[1,src[1]]=1
    times={round(u*w*w)+1:u for u in cfg['M_over_W2']}
    data=[]
    for step in range(1,max(times)+1):
        v=A@v
        c=v[0]
        v/=c
        for j in range(2):
            z[j]=(B@z[j])/c
        if step in times:
            u=times[step]
            vals=w*z[[0,1,1],[src[0],src[1],src[0]]]
            if not np.isfinite(vals).all() or min(vals)<=0: raise ValueError(vals)
            n=np.arange(1,cfg['reference_terms']+1)
            for (x,y),val in zip(cfg['site_fractions'],vals):
                lim=2*np.sum(np.exp(-np.pi**2*cc.a/(1-cc.a)**2*n*n*u)*np.sin(np.pi*n*x)*np.sin(np.pi*n*y))
                data.append(dict(u=u,M=step-1,x=x,y=y,scaled=val,limit=lim))
    return data

def main():
    start=time.time()
    root=cc.root
    design=root/'dev_artifacts/physics/endpoints_design.json'
    cfg=json.loads(design.read_text())
    jobs=[(w,b) for prefix in ('','extra_') for w in cfg[prefix+'widths'] for b in cfg[prefix+'levels']]
    out=Path(sys.argv[1])
    out.mkdir(parents=True)
    bad=skip=0
    rows=out/'raw.jsonl'
    with rows.open('x') as f:
        for w,b in jobs:
            item=dict(w=w,b=b,cpu_start=time.process_time())
            try:
                if time.process_time()>cfg['cpu_limit'] or bad:
                    skip+=1;item.update(status='skipped',reason='time or prior failure')
                else:
                    data=compute(w,b,cfg)
                    item.update(data=data)
                    if w==8:
                        base=compute(w,b,cfg,True)
                        item['dense_max']=max(abs(s['scaled']-d['scaled']) for s,d in zip(base,data))
                        assert item['dense_max']<1e-10
                    item['status']='completed'
            except Exception:
                item.update(status='failed',reason=traceback.format_exc());bad+=1
            item['cpu_end']=time.process_time()
            print(json.dumps(item),file=f,flush=True)
            print(w,b,item['status'],item.get('reason',''),item['cpu_end'],flush=True)
    meta=dict(run_id=out.name,task_id='P3-endpoints',command=[sys.executable,*sys.argv],start=start,end=time.time(),
        resources=dict(wall_seconds=time.time()-start,cpu_seconds=time.process_time(),peak_kib=resource.getrusage(0).ru_maxrss),
        environment=[platform.platform(),sys.version,np.__version__,scipy.__version__],
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        fingerprints={str(p.relative_to(root)):cc.digest(p) for p in [design,Path(__file__).resolve(),Path(cc.__file__),Path(cc.__file__).with_name('tower_check.py')]},
        scheduled=len(jobs),completed=len(jobs)-bad-skip,failed=bad,skipped=skip,accepted=0,abstained=0,
        status='incomplete' if bad+skip else 'completed',stop_reason='failed or time' if bad+skip else 'all jobs',
        outputs={str(rows):cc.digest(rows)},log=str(out/'summary.json'))
    (out/'summary.json').write_text(json.dumps(meta,indent=2))
    if bad+skip: sys.exit(1)
if __name__=='__main__':main()
