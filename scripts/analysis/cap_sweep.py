"""Parity-resolved path transfers via prefix bits. Pass an unused output directory."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / 'dev_artifacts/physics/cap_spec.json'
CFG = json.loads(SPEC.read_text())
T = math.sqrt(2)-1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revision(root):
    if (root/'.git').exists():
        return subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    return (root/'REVISION').read_text().strip() if (root/'REVISION').exists() else None


def counts(i, bits):
    result = torch.zeros_like(i, dtype=torch.int8)
    for j in range(bits):
        result += ((i >> j) & 1).to(torch.int8)
    return result


def geometry(w, r, device, t=T, a=T):
    # Bit j is the parity through site j. The missing last bit is r.
    i = torch.arange(1 << (w-1), dtype=torch.int32, device=device)
    n = counts(i ^ ((i << 1) ^ (r << (w-1))), w)
    powers = [1.]
    for _ in range(2*w):
        powers.append(powers[-1]*math.sqrt(t))
    powers = torch.tensor(powers, device=device, dtype=torch.float64)
    transverse = [1.]
    for _ in range(w-1):
        transverse.append(transverse[-1]*a)
    c = torch.tensor(transverse,device=device,dtype=torch.float64)
    return n, powers[n.long()], c[counts(i,w-1).long()]


def apply(x, d, w, a=T):
    z = x*d
    for j in range(w-1):
        block = z.view(-1,2,1 << j)
        z = torch.add(block, block.flip(1), alpha=a).view(-1)
    return z*d


def control(w,b,r,root,square,stats,t,a):
    masks = np.array([i for i in range(1<<w) if i.bit_count()%2==r and i.bit_count()<=2*b+r])
    factors = np.zeros(1<<w)
    factors[0] = 1
    for j in range(w-1):
        factors += a*factors[np.arange(1<<w)^(3<<j)]
    d = np.array([t**(int(i).bit_count()/2) for i in masks])
    op = d[:,None]*factors[np.bitwise_xor.outer(masks,masks)]*d[None,:]
    val, v = np.linalg.eigh(op)
    errors = [abs(root-val[-1])]
    if not r:
        # The empty-mask column is the exact end vector.
        u = op[:,0]
        errors.append(abs(1-(u @ np.linalg.matrix_power(op,w-1) @ u)/square))
        if stats:
            n = np.array([i.bit_count() for i in range(1<<w) if i.bit_count()%2==0])
            mean = n @ v[:,-1]**2
            errors.extend([abs(mean-stats[0]), abs((n-mean)**2 @ v[:,-1]**2-stats[1])])
    return max(errors)


def solve(w,b,r,geom,t=T,a=T):
    n, weights, boundary = geom
    keep = n <= 2*b+r
    d = weights*keep
    x = d*boundary if r==0 else d
    history = []
    square = stats = None
    for step in range(1,CFG['max_steps']+1):
        y = apply(x,d,w,a)
        if step==w-1 and not r:
            square = float(torch.dot(y,d*boundary))
        if step>=w and step%8==0:
            # Give excluded coordinates a ratio equal to a retained one.
            ratio = torch.where(keep, y/x, y[0]/x[0])
            lo, hi = map(float,torch.aminmax(ratio))
            if not 0 < lo <= hi < math.inf:
                raise ArithmeticError((w,b,r,lo,hi))
            history.append([step,lo,hi])
            if math.log(hi/lo) <= CFG['root_log_spread']:
                root = (hi+lo)/2
                residual = float(torch.linalg.vector_norm(y-root*x)/torch.linalg.vector_norm(y))
                if b==w//2 and not r:
                    prob = x.square()
                    prob /= prob.sum()
                    m = n.double()
                    mean = float(torch.dot(prob,m))
                    stats = [mean,float(torch.dot(prob,(m-mean).square()))]
                result = dict(root=root,history=history,residual=residual,square=square,moments=stats)
                if w<=8:
                    result['dense_error'] = control(w,b,r,root,square,stats,t,a)
                return result
        x = y/hi if step>=w and step%8==0 else y
    raise ArithmeticError((w,b,r,history))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--widths',type=int,nargs='+',default=CFG['widths'])
    parser.add_argument('--anisotropy',type=float,choices=[0.5,1.,2.],default=1.)
    args = parser.parse_args()
    s = args.anisotropy
    c = math.hypot(1,s)
    t,a = 1/(s+c),s/(1+c)
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    start = time.time()
    meta = dict(command=sys.argv,run_id=out.name,git=revision(ROOT),start=start,
        python=sys.version,numpy=np.__version__,torch=torch.__version__,platform=platform.platform(),
        device=args.device, scheduled=sum(w//2+1 for w in args.widths),failed=0,completed=0,
        fingerprints={p.name:digest(p) for p in [Path(__file__),SPEC,SPEC.with_name("aniso_spec.json")]})
    if args.device.startswith('cuda'):
        meta.update(gpu=torch.cuda.get_device_name(args.device),cuda=torch.version.cuda)
    try:
        with (out/'raw.jsonl').open('x') as rows:
            for w in args.widths:
                assert w in CFG['widths'] or w == 28
                geom = [geometry(w,r,args.device,t,a) for r in range(2)]
                for b in range(w//2+1):
                    row = dict(w=w,b=b,s=s,start=time.time())
                    try:
                        if time.time()-start>CFG['timeout_seconds']:
                            raise TimeoutError
                        for r,key in enumerate(['even','odd']):
                            ans = solve(w,b,r,geom[r],t,a)
                            row[key] = ans
                            if ans.get('dense_error',0)>1e-9:
                                raise ArithmeticError('dense check')
                        gap = math.log(row['even']['root']/row['odd']['root'])
                        if b==0:
                            k = t*a**np.abs(np.subtract.outer(np.arange(w),np.arange(w)))
                            row['k_error'] = abs(gap+math.log(np.linalg.eigvalsh(k)[-1]))
                            assert row['k_error']<1e-9
                        if b==w//2:
                            j = np.eye(w)*(1+s*s)-(np.eye(w,k=1)+np.eye(w,k=-1))*s*s/2
                            j[0,0] -= s*s/2
                            j[-1,-1] -= a*a*s*s/2
                            row['jacobi_error'] = abs(gap-np.arccosh(np.linalg.eigvalsh(j)[0]))
                            assert row['jacobi_error']<1e-9
                        row.update(gap=gap,status='completed')
                        meta['completed'] += 1
                    except Exception:
                        row.update(status='failed',reason=traceback.format_exc())
                        meta['failed'] += 1
                        raise
                    finally:
                        row['end'] = time.time()
                        print(json.dumps(row),file=rows,flush=True)
                        print(w,b,row['status'],row.get('gap'),round(row['end']-start,3),flush=True)
                del geom
    finally:
        meta.update(end=time.time(),cpu=time.process_time(),peak_kib=resource.getrusage(0).ru_maxrss,
                    bytes_gpu=torch.cuda.max_memory_allocated(args.device) if args.device.startswith('cuda') else 0,
                    sha256=digest(out/'raw.jsonl'))
        (out/'runtime.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    main()
