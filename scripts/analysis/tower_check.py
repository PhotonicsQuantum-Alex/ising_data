"""Open critical Ising strip. Run as a script with an unused output directory."""
import critical_check as cc
import json, platform, resource, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import scipy
from scipy.sparse.linalg import LinearOperator, eigsh

root = cc.root
base = root/'dev_artifacts/physics/tower1'


def reference(w):
    j = np.eye(w)*2 - np.eye(w,k=1)/2 - np.eye(w,k=-1)/2
    j[0,0] -= .5
    j[-1,-1] -= .5*cc.a**2
    return np.arccosh(np.linalg.eigvalsh(j)[:3])


def dense(w,b,r):
    masks = np.array([i for i in range(1<<w)
                      if i.bit_count()%2 == r and i.bit_count() <= 2*b+r])
    transverse = np.zeros(1<<w)
    transverse[0] = 1.
    for j in range(w-1):
        transverse += cc.a*transverse[np.arange(1<<w)^(3<<j)]
    d = np.array([cc.t**(int(i).bit_count()/2) for i in masks])
    return d[:,None]*transverse[masks[:,None]^masks]*d[None,:]


def level_one(w,r):
    # Two degrees only. Unsigned masks also represent the last site at W=64.
    sets = []
    for k in (r,r+2):
        import itertools
        pts = np.asarray(list(itertools.combinations(range(w),k)), dtype=np.uint64)
        masks = np.sum(np.uint64(1)<<pts, axis=1, dtype=np.uint64)
        idx = np.argsort(masks)
        sets.append(masks[idx])
    lo,hi = sets
    # scipy helper uses Python integer shifts. Ensure uint64 in the top bit.
    pairs = cc.pair_matrix(lo,hi,pts[idx])
    adj = pairs.T.tocsr()
    f,g = (cc.compound(w,m,k) for m,k in zip(sets,(r,r+2)))
    def mv(x):
        u,v = x[:len(lo)],x[len(lo):]
        z = f(u+adj@v)
        return np.concatenate((z,g(v)+pairs@z))
    n = len(lo)+len(hi)
    return LinearOperator((n,n),matvec=mv,dtype=float)


def roots(op,k,seed):
    n = op.shape[0]
    if n <= 16 and isinstance(op,np.ndarray):
        e,v = np.linalg.eigh(op)
    else:
        e,v = eigsh(op,k=k,which='LA',tol=1e-12,
                    v0=np.random.default_rng(seed).normal(size=n))
    idx = np.argsort(-e)[:k]
    vals = e[idx]
    residual = [float(np.linalg.norm(op@v[:,i]-e[i]*v[:,i])/abs(e[i])) for i in idx]
    return dict(dimension=n,roots=vals.tolist(),residual=residual)


def main():
    start = time.time()
    cfg = json.loads((base/'design.json').read_text())
    out = Path(sys.argv[1]) if len(sys.argv)>1 else base
    out.mkdir(exist_ok=True,parents=True)
    files = [Path(__file__).resolve(),Path(cc.__file__),base/'design.json']
    jobs = [('dense',w,b) for w in cfg['dense_widths'] for b in range(w//2+1)]
    jobs += [('matrix_free',w,1) for w in cfg['matrix_free_widths']]
    info = dict(run_id=out.name,task_id='tower',start=start,command=[sys.executable,*sys.argv],
                git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
                python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
                fingerprints={str(p.relative_to(root)):cc.digest(p) for p in files},threads=1,
                scheduled=len(jobs),accepted=None,abstained=None)
    good = {}
    failed = skipped = 0
    blocked = set()
    with (out/'raw.jsonl').open('x') as f:
        for kind,w,b in jobs:
            row = dict(kind=kind,width=w,b=b,cpu_start=time.process_time())
            try:
                if time.process_time() > cfg['cpu_seconds']-5 or kind in blocked:
                    skipped += 1
                    row.update(status='skipped',reason='pilot failed' if kind in blocked else 'budget')
                else:
                    ref = reference(w)
                    row.update(exact=ref.tolist())
                    for r,key in enumerate(['even','odd']):
                        op = dense(w,b,r) if kind=='dense' else level_one(w,r)
                        row[key] = roots(op,len(ref) if r else 1,cfg['seed']+w*100+b*2+r)
                        del op
                    gaps = np.log(row['even']['roots'][0]/np.asarray(row['odd']['roots']))
                    err = np.abs(gaps/ref-1)
                    row.update(gaps=gaps.tolist(),scaled=(w*w*gaps).tolist(),relative=err.tolist())
                    if not np.isfinite(err).all() or max(row['even']['residual']+row['odd']['residual'])>1e-9:
                        raise ArithmeticError('nonfinite or residual')
                    if kind=='dense' and b==w//2 and max(err)>1e-9:
                        raise ArithmeticError('exact control')
                    if kind=='matrix_free' and w in cfg['dense_widths']:
                        row['dense_error'] = float(max(abs(gaps/good['dense',w,1]['gaps']-1)))
                        if row['dense_error']>1e-9:
                            raise ArithmeticError('dense cross-check')
                    row['status'] = 'completed'
                    good[kind,w,b] = row
            except Exception:
                failed += 1
                row.update(status='failed',reason=traceback.format_exc())
                if w<=4 or (kind=='matrix_free' and w<=12):
                    blocked.add(kind)
            row.update(cpu_end=time.process_time())
            print(json.dumps(row),file=f,flush=True)
            print(kind,w,b,row['status'],row.get('scaled'),row['cpu_end'],flush=True)
    summary = {}
    for w in cfg['dense_widths']:
        if all(('dense',w,b) in good for b in range(w//2+1)):
            errors = [good['dense',w,b]['relative'] for b in range(w//2+1)]
            summary[w] = dict(first=next((b for b,e in enumerate(errors) if e[0]<=.05),None),
                              all=next((b for b,e in enumerate(errors) if max(e)<=.05),None))
    with (out/'threshold.json').open('x') as f:
        json.dump(summary,f,indent=2)
    info.update(end=time.time(),cpu=time.process_time(),peak_KiB=resource.getrusage(0).ru_maxrss,
                failed=failed,skipped=skipped,completed=len(good),
                status='complete' if len(jobs)==len(good) else 'incomplete',
                outputs={name:cc.digest(out/name) for name in ['raw.jsonl','threshold.json']})
    with (out/'runtime.json').open('x') as f:
        json.dump(info,f,indent=2)


if __name__=='__main__':
    main()
