"""Independent reflection-resolved check of the critical b=1 odd spectrum."""
import tower_check as tower
from critical_check import digest, root, t
from itertools import combinations
from pathlib import Path
import json, platform, resource, subprocess, sys, time, traceback
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

base = root/'dev_artifacts/physics/reflection1'


def reversal(w):
    # Same coordinate order as level_one. Spatial reflection permutes bits
    # without a wedge sign in the physical occupation basis.
    masks = [m for k in (1,3) for m in sorted(
             sum(1 << i for i in s) for s in combinations(range(w),k))]
    pos = {m:i for i,m in enumerate(masks)}
    rev = np.array([pos[int(f'{m:0{w}b}'[::-1],2)] for m in masks])
    idx = np.arange(len(masks))
    if not (np.array_equal(rev[rev],idx) and np.all(rev!=idx)):
        raise ValueError('expected only two-site orbits at even width')
    return masks,rev


def direct(w,masks):
    # On a path the boundary determines the transverse edge subset uniquely.
    def distance(m):
        pts = [j for j in range(w) if m & (1 << j)]
        return sum(b-a for a,b in zip(pts[::2],pts[1::2]))
    return np.array([[t**(distance(i^j)+(i.bit_count()+j.bit_count())//2)
                      for i in masks] for j in masks])


def check(row,prior,tolerance):
    w = row['width']
    masks,rev = reversal(w)
    op = tower.level_one(w,1)
    left = np.flatnonzero(np.arange(len(rev))<rev)
    n = len(left)
    dense = direct(w,masks) if w<=12 else None
    tests = []
    row['blocks'] = []
    merged = []
    for sign in (1,-1):
        q = csr_matrix((np.tile([1.,sign],n)/np.sqrt(2),
                        np.column_stack((left,rev[left])).ravel(),np.arange(n+1)*2),
                       shape=(n,2*n))
        lift = q.T.tocsr()
        block = LinearOperator((n,n),matvec=lambda v:q@(op@(lift@v)),dtype=float)
        seed = 73000+2*w+int(sign<0)
        values,vectors = eigsh(block,k=3,which='LA',tol=1e-12,
                               v0=np.random.default_rng(seed).normal(size=n))
        values,vectors = values[::-1],lift@vectors[:,::-1]
        errors = [float(np.linalg.norm(op@v-e*v)/e) for e,v in zip(values,vectors.T)]
        flags = [float(v@v[rev]) for v in vectors.T]
        item = dict(sign=sign,dimension=n,seed=seed,roots=values.tolist(),
                    residual=errors,reflection=flags)
        row['blocks'].append(item)
        tests.extend(errors)
        tests.extend(abs(x-sign) for x in flags)
        if dense is not None:
            full = np.linalg.eigvalsh(q@(dense@lift))[-3:][::-1]
            item['direct'] = full.tolist()
            item['direct_error'] = float(max(abs(values/full-1)))
            tests.append(item['direct_error'])
        merged.extend((float(e),sign) for e in values)
    merged.sort(reverse=True)
    vals = np.array([x[0] for x in merged[:3]])
    row['merged'] = merged
    row['signs'] = [x[1] for x in merged[:3]]
    row['tower_error'] = float(max(abs(vals/prior['odd']['roots']-1)))
    tests.append(row['tower_error'])
    if dense is not None:
        ref,vecs = np.linalg.eigh(dense)
        row['direct'] = ref[-3:][::-1].tolist()
        row['direct_error'] = float(max(abs(vals/row['direct']-1)))
        flags = [float(v@v[rev]) for v in vecs[:,-3:][:,::-1].T]
        row['direct_reflection'] = flags
        tests.extend(abs(x-y) for x,y in zip(flags,row['signs']))
        tests.append(row['direct_error'])
    if not np.isfinite(tests).all() or max(tests)>tolerance:
        raise ArithmeticError('residual, reflection or root comparison failed')


def main():
    start = time.time()
    out = Path(sys.argv[1]) if len(sys.argv)>1 else base
    out.mkdir(exist_ok=True,parents=True)
    cfg = json.loads((base/'design.json').read_text())
    source = tower.base/'raw.jsonl'
    files = [Path(__file__).resolve(),Path(tower.__file__),Path(tower.cc.__file__),
             base/'design.json',source,tower.base/'runtime.json']
    prior = {r['width']:r for r in map(json.loads,source.read_text().splitlines())
             if r['kind']=='matrix_free' and r['status']=='completed'}
    if digest(source)!=json.loads((tower.base/'runtime.json').read_text())['outputs'][source.name]:
        raise ValueError('tower1 checksum')
    info = dict(run_id=out.name,task_id='reflection',start=start,command=[sys.executable,*sys.argv],
                git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
                python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
                fingerprints={str(p.relative_to(root)):digest(p) for p in files},threads=1,
                scheduled=len(cfg['widths']),accepted=None,abstained=None)
    failed = skipped = 0
    with (out/'raw.jsonl').open('x') as f:
        for w in cfg['widths']:
            row = dict(width=w,b=1,cpu_start=time.process_time())
            if failed or time.process_time()>cfg['budget_cpu_seconds']-5:
                skipped += 1
                row.update(status='skipped',reason='failed pilot' if failed else 'budget')
            else:
                try:
                    check(row,prior[w],cfg['tolerance'])
                    row.update(status='completed')
                except Exception:
                    failed += 1
                    row.update(status='failed',reason=traceback.format_exc())
            row['cpu_end'] = time.process_time()
            print(json.dumps(row),file=f,flush=True)
            print(w,row['status'],row.get('signs'),row.get('reason'))
    info.update(end=time.time(),cpu=time.process_time(),peak_KiB=resource.getrusage(0).ru_maxrss,
                failed=failed,skipped=skipped,completed=info['scheduled']-failed-skipped,
                status='incomplete' if failed+skipped else 'complete',
                outputs={'raw.jsonl':digest(out/'raw.jsonl')})
    with (out/'runtime.json').open('x') as f:
        json.dump(info,f,indent=2)


if __name__=='__main__':
    main()
