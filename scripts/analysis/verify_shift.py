"""Check the fixed-width high-temperature rate shift against direct Perron roots."""
from pathlib import Path
from itertools import combinations
from functools import lru_cache
from collections import Counter
from datetime import datetime, timezone
import hashlib, json, platform, resource, subprocess, sys, time, traceback
import mpmath as mp

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'dev_artifacts/physics'
DESIGN = BASE/'shift1/design.json'


def graph(name):
    if name == 'grid3':
        return 9, [(a,a+k) for a in range(9) for k in (1,3)
                   if a+k < 9 and (k == 3 or a%3 < 2)]
    n = int(name[1:])
    if name[0] == 'P':
        return n, [(i,i+1) for i in range(n-1)]
    assert name[0] == 'K'
    return n, list(combinations(range(n),2))


def masks(n, r):
    return [a for a in range(1 << n) if a.bit_count()%2 == r]


def predictions(n, edges, b):
    """Compute a matching polynomial coefficient without using the transfer."""
    graph = mp.zeros(n)
    for i,j in edges:
        graph[i,j] = graph[j,i] = 1
    _,vectors = mp.eigsy(graph)
    v = [abs(vectors[i,n-1]) for i in range(n)]

    @lru_cache(None)
    def matching(a):
        if not a:
            return 1
        i = (a & -a).bit_length()-1
        return sum(matching(a ^ (1 << i) ^ (1 << j)) for j in range(n)
                   if (a >> j)&1 and graph[i,j])

    k = 2*b+2
    even = sum(matching(a)**2 for a in masks(n,0) if a.bit_count()==k)
    odd = sum(sum(v[i]*matching(a ^ (1 << i)) for i in range(n) if (a >> i)&1)**2
              for a in masks(n,1) if a.bit_count()==k+1)
    return mp.mpf(even),mp.mpf(odd)


def orbits(name,n,r):
    """For grid3 use the rotation/reflection invariant subspace containing the Perron vector."""
    if name != 'grid3':
        return [[i] for i in masks(n,r)]
    todo = set(masks(n,r))
    blocks = []
    while todo:
        a = min(todo)
        group = set()
        for _ in range(4):
            group.add(a)
            group.add(sum(1 << (3*(i//3)+2-i%3) for i in range(n) if (a >> i)&1))
            a = sum(1 << (3*(i%3)+2-i//3) for i in range(n) if (a >> i)&1)
        assert group <= todo
        todo -= group
        blocks.append(sorted(group))
    return blocks


def polynomials(n,edges):
    terms = [Counter() for _ in range(1 << n)]
    for mask in range(1 << len(edges)):
        a = 0
        for e,(i,j) in enumerate(edges):
            if (mask >> e)&1:
                a ^= (1 << i) ^ (1 << j)
        terms[a][mask.bit_count()] += 1
    return terms


def roots(t,r,b,blocks,coeff):
    # Orthogonal projection onto normalized orbit indicators.
    m = len(blocks)
    mat = mp.zeros(m)
    for i,g in enumerate(blocks):
        for j in range(i+1):
            h = blocks[j]
            val = sum(coeff[g[0]^a] for a in h)
            exponent = (g[0].bit_count()+h[0].bit_count())//2
            mat[i,j] = mat[j,i] = val*t**exponent*mp.sqrt(mp.mpf(len(g))/len(h))
    keep = [i for i,g in enumerate(blocks) if g[0].bit_count() <= r+2*b]
    sub = mp.matrix([[mat[i,j] for j in keep] for i in keep])
    full = mp.eigsy(mat,eigvals_only=True)[m-1]
    restricted = mp.eigsy(sub,eigvals_only=True)[len(keep)-1]
    return full,restricted


def evaluate(t,b,groups,terms,pred):
    coeff = [sum(c*t**p for p,c in polynomial.items()) for polynomial in terms]
    pairs = [roots(t,r,b,groups[r],coeff) for r in (0,1)]
    (e,f),(o,p) = pairs
    scale = t**(4*b+4)
    obs = [(e-f)/scale,(o-p)/(t*scale),(mp.log(f/p)-mp.log(e/o))/scale]
    expected = [*pred,pred[1]-pred[0]]
    errors = [abs(x-y) for x,y in zip(obs,expected)]
    def fmt(seq):
        return [mp.nstr(x,mp.mp.dps) for x in seq]
    return dict(roots_even=fmt([e,f]),roots_odd=fmt([o,p]),scaled=fmt(obs),
                theory=fmt(expected),absolute_errors=fmt(errors),
                within_tolerance=bool(max(errors) < mp.mpf('1e-4') and
                    (abs(expected[-1]) < mp.mpf('1e-80') or expected[-1]*obs[-1]>0)))


def main():
    design = json.loads(DESIGN.read_text())
    mp.mp.dps = design['digits']
    out = BASE/sys.argv[1]
    out.mkdir(exist_ok=True)
    raw = out/'raw.jsonl'
    digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    utc = lambda: datetime.now(timezone.utc).isoformat()
    spec = dict(run_id=out.name, start=utc(), command=[sys.executable,*sys.argv],
                python=platform.python_version(),mpmath=mp.__version__,platform=platform.platform(),
                commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                design_sha256=digest(DESIGN),script_sha256=digest(Path(__file__)),
                root_order=['full','restricted'],coefficient_order=['even','odd','odd_minus_even'])
    with (out/'spec.json').open('x') as f:
        json.dump(spec,f,indent=2)
    start = time.perf_counter()
    nrows = failed = missed = 0
    try:
        with raw.open('x') as f:
            for name,b in design['cases']:
                n,edges = graph(name)
                groups = [orbits(name,n,r) for r in (0,1)]
                pred = predictions(n,edges,b)
                terms = polynomials(n,edges)
                for exponent in design['t_exponents']:
                    row = dict(graph=name,b=b,t='1e-'+str(exponent),dimensions=list(map(len,groups)))
                    try:
                        row.update(evaluate(mp.mpf(row['t']),b,groups,terms,pred),status='ok')
                        if exponent == max(design['t_exponents']):
                            missed += int(not row['within_tolerance'])
                        print(name,exponent,[float(x) for x in row['scaled']],flush=True)
                    except Exception:
                        failed += 1
                        row.update(status='failed',reason=traceback.format_exc())
                    print(json.dumps(row),file=f,flush=True)
                    nrows += 1
                if name=='K2':
                    assert not failed and not missed
    finally:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        report = dict(end=utc(),scheduled=len(design['cases'])*len(design['t_exponents']),
                      records=nrows,failed=failed,abstained=0,accepted=None,missed=missed,
                      wall=time.perf_counter()-start,cpu=usage.ru_utime+usage.ru_stime,
                      peak_process_KiB=usage.ru_maxrss,raw_sha256=digest(raw))
        with (out/'runtime.json').open('x') as f:
            json.dump(report,f,indent=2)
    assert not failed and not missed and nrows==report['scheduled']


if __name__=='__main__':
    main()
