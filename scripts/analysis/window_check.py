"""End-spin distortion and a narrow temperature window. Single-thread CPU."""
import critical_check as cc
import tower_check
from endpoints import transfer
import numpy as np
import scipy
import time,sys,platform,json,subprocess,resource,traceback
from pathlib import Path

def direct(op0,op1,m,i):
    v=np.zeros(op0.shape[0]); v[0]=1
    z=np.zeros(op1.shape[0]); z[i]=1
    for _ in range(m+1):
        v=op0@v
        z=(op1@z)/v[0]
        v/=v[0]
    return z[i]

def spin(w,m,beta):
    z=1-2*((np.arange(2**w)[:,None]>>np.arange(w))&1)
    weights=np.exp(beta*.5*np.sum(z[:,1:]*z[:,:-1],axis=1))
    P=weights[:,None]*np.exp(beta*(z@z.T))*weights[None,:]
    u=weights*z[:,w//2-1]
    P/=np.linalg.eigvalsh(P)[-1]
    v=np.linalg.matrix_power(P,m)
    return float((u@v@u)/(weights@v@weights))

def main():
    start=time.time()
    out=Path(sys.argv[1]); out.mkdir(parents=True)
    folder=cc.root/'dev_artifacts/physics'
    spec=folder/'window_spec.json'
    cfg=json.loads(spec.read_text())
    old=folder/'endpoints1/raw.jsonl'
    prev={(r['w'],r['b']):r['data'][6]['scaled'] for r in map(json.loads,old.read_text().splitlines())}
    rows=out/'raw.jsonl'
    bad=skip=0
    with rows.open('x') as f:
        for w in cfg['widths']:
            m=int(cfg['aspect']*w**2)
            for x in cfg['x']:
                r=dict(w=w,x=x,m=m)
                try:
                    if bad or time.process_time()>cfg['cpu_limit']:
                        skip+=1;r.update(status='skipped')
                    else:
                        beta=np.arcsinh(1.)/2+x/w**2
                        t=cc.t=cc.a=np.tanh(beta)
                        gamma=cc.controls(w)['full'] if not x else None
                        r.update(beta=beta,t=t,gamma=gamma)
                        if w==cfg['exact_width']:
                            idx=sum(i.bit_count()%2 for i in range(1<<(w//2-1)))
                            parity=direct(*(tower_check.dense(w,w//2,k) for k in [0,1]),m,idx)/t
                            exact=spin(w,m,beta)
                            r.update(full_scaled=t*w*exact,full_difference=abs(exact-parity))
                            assert abs(exact-parity)<1e-12
                            if not x: assert exact<np.exp(-gamma*m)
                        for b in cfg['levels']:
                            q=w*direct(transfer(w,b,0),transfer(w,b,1),m,w//2-1)
                            assert q>0 and np.isfinite(q)
                            r[str(b)]=q
                            if not x:assert abs(q-prev[w,b])<1e-10
                        r.update(status='completed')
                except Exception:
                    r.update(status='failed',reason=traceback.format_exc());bad+=1
                print(json.dumps(r),file=f,flush=True)
    info=dict(run_id=out.name,task_id='P3-window',command=[sys.executable,*sys.argv],start=start,end=time.time(),
        resources=dict(wall_seconds=time.time()-start,cpu_seconds=time.process_time(),peak_kib=resource.getrusage(0).ru_maxrss),
        environment=[platform.platform(),sys.version,np.__version__,scipy.__version__],
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        fingerprints={str(p.relative_to(cc.root)):cc.digest(p) for p in [spec,old,Path(__file__).resolve(),Path(cc.__file__),Path(cc.__file__).with_name('tower_check.py'),Path(cc.__file__).with_name('endpoints.py')]},
        scheduled=18,completed=18-bad-skip,failed=bad,skipped=skip,accepted=0,abstained=0,
        status='incomplete' if bad+skip else 'completed',stop_reason='failed or time' if bad+skip else 'all jobs',
        outputs={str(rows):cc.digest(rows)},log=str(out/'summary.json'))
    (out/'summary.json').write_text(json.dumps(info,indent=2))
    if bad+skip:sys.exit(1)
if __name__=='__main__':main()
