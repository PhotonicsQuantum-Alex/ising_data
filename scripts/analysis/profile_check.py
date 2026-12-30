"""Critical free-end profile by scaled Gaussian evolution and powers of retained blocks."""
import critical_check as cc
from endpoints import transfer
from tower_check import dense
import numpy as np
import scipy
from pathlib import Path
import platform,time,json,resource,subprocess,sys,traceback

def gaussian(w):
    h=-np.log(cc.t)/2
    l=np.kron([[np.cosh(h),np.sinh(h)],[np.sinh(h),np.cosh(h)]],np.eye(w))
    c=np.eye(2*w)
    i=np.arange(1,w); j=i+w-1
    c[i,i]=c[j,j]=np.sqrt(2)
    c[i,j]=c[j,i]=-1
    mat=l@c@l
    val,v=np.linalg.eigh(mat)
    pos=val[w:]
    assert pos[0]>1 and np.max(abs(pos*val[w-1::-1]-1))<1.e-11
    x,y=np.split(v[:,w:]*np.sqrt(2),2)
    p=(x+y)/2; q=(x-y)/2
    inv=np.linalg.inv(p)
    z=inv@q
    err=max(np.linalg.norm(inv@p-np.eye(w),np.inf),np.linalg.norm(z+z.T,np.inf))
    assert err<1e-9
    gap=np.log(pos[0])
    def kernel(m):
        d=np.exp(-(m+1)*np.log(pos))
        r=np.sqrt(d)
        b=(r[:,None]*z)*r
        a=r[:,None]*inv
        k=a.T@np.linalg.solve(np.eye(w)+b@b.T,a)
        return k[w//2-1]
    assert max(abs(kernel(0)-cc.t**(1+abs(np.arange(w)-w//2+1))))<1e-10
    return kernel,float(gap),float(err)

def profile(w,b,m,full=False):
    if full:
        op=dense
        odd=[i for i in range(1<<w) if i.bit_count()%2]
        sites=[odd.index(1<<j) for j in range(w)]
    else:
        op=transfer
        sites=list(range(w))
    e,o=[op(w,b,r) for r in (0,1)]
    v=np.zeros(e.shape[0]); v[0]=1
    z=np.zeros(o.shape[0]); z[sites[w//2-1]]=1
    for _ in range(m+1):
        v=e@v
        z=(o@z)/v[0]
        v/=v[0]
    return z[sites]

def main():
    start=time.time()
    root=cc.root
    out=Path(sys.argv[1]); out.mkdir(parents=True)
    spec=root/'dev_artifacts/physics/profile_spec.json'
    cfg=json.loads(spec.read_text())
    win=spec.parent/'window1/raw.jsonl'
    prior={r['w']:r for r in map(json.loads,win.read_text().splitlines()) if r['x']==0}
    widths=cfg['widths']+cfg['reference_only_widths']
    rows=out/'raw.jsonl'
    bad=skip=0
    with rows.open('x') as f:
        for w in widths:
            r=dict(w=w,profiles=[])
            try:
                if bad or time.process_time()>cfg['time_limit']:
                    skip+=1;r.update(status='skipped')
                else:
                    kernel,gap,err=gaussian(w)
                    r.update(gamma=gap,orth_error=err)
                    for ratio in cfg['length_ratios']:
                        m=round(w*ratio)
                        exact=kernel(m)
                        cell=dict(m=m,exact=exact.tolist())
                        r['profiles'].append(cell)
                        assert min(exact)>0 and max(exact)<=cc.t*np.exp(-m*gap)
                        if w==8:
                            cell['dense_error']=max(abs(exact-profile(w,w//2,m,True)))
                            assert cell['dense_error']<1e-10
                        if w in prior:
                            for b in cfg['levels']:
                                part=profile(w,b,m)
                                assert min(part)>0
                                cell[str(b)]=part.tolist()
                    if w in prior:
                        m=prior[w]['m']
                        r['full_scaled']=w*kernel(m)[w//2-1]
                        assert r['full_scaled']<=cc.t*w*np.exp(-m*gap)
                        if w==8:assert abs(r['full_scaled']-prior[w]['full_scaled'])<1e-10
                    r['status']='completed'
            except Exception:
                r.update(status='failed',reason=traceback.format_exc());bad+=1
            print(json.dumps(r),file=f,flush=True)
            print(w,r.get('full_scaled'),r.get('reason',''),r['status'],flush=True)
    info=dict(run_id=out.name,task_id='P3-profile',command=[sys.executable,*sys.argv],start=start,end=time.time(),
        resources=dict(wall_seconds=time.time()-start,cpu_seconds=time.process_time(),peak_kib=resource.getrusage(0).ru_maxrss),
        environment=[platform.platform(),sys.version,np.__version__,scipy.__version__],
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        fingerprints={str(p.relative_to(root)):cc.digest(p) for p in [spec,win,Path(__file__).resolve(),Path(cc.__file__),Path(cc.__file__).with_name('tower_check.py'),Path(cc.__file__).with_name('endpoints.py')]},
        scheduled=len(widths),completed=len(widths)-bad-skip,failed=bad,skipped=skip,accepted=0,abstained=0,
        status='incomplete' if bad+skip else 'completed',stop_reason='failed or time' if bad+skip else 'all jobs',
        outputs={str(rows):cc.digest(rows)},log=str(out/'summary.json'))
    (out/'summary.json').write_text(json.dumps(info,indent=2))
    if bad+skip:sys.exit(1)
if __name__=='__main__':main()
