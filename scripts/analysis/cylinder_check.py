"""Check the critical cylinder transfer, with an independent dense smoke test."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import traceback

os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / 'dev_artifacts/physics/cylinder_spec.json'
CONFIG = json.loads(SPEC.read_text())
DIGITS = CONFIG['precision']


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dense(w, b, mode):
    """Independent transverse enumeration in the original site basis."""
    t = np.sqrt(2.) - 1
    c = np.zeros(1 << w)
    for edge in range(1 << w):
        rot = ((edge << 1) % (1 << w)) | (edge >> (w - 1))
        c[edge ^ rot] += t ** edge.bit_count()
    parity = int(mode is not None)
    masks = [i for i in range(1 << w)
             if i.bit_count() % 2 == parity and i.bit_count() <= 2 * b + parity]
    weight = np.array([t ** (i.bit_count() / 2) for i in masks])
    mat = weight[:, None] * c[np.bitwise_xor.outer(masks, masks)] * weight
    if parity:
        orbits, used = [], set()
        for i in masks:
            if i in used:
                continue
            j, col = i, np.zeros(len(masks), complex)
            while j not in used:
                used.add(j)
                col[masks.index(j)] = np.exp(2j * np.pi * mode * np.count_nonzero(col) / w)
                j = ((j << 1) % (1 << w)) | (j >> (w - 1))
            period = np.count_nonzero(col)
            if mode * period % w == 0:
                orbits.append(col / np.sqrt(period))
        u = np.array(orbits).T
        mat = u.conj().T @ mat @ u
    # Empty mask in even parity, normalized singleton Fourier vector in odd parity.
    values, vecs = np.linalg.eigh(mat)
    return values[-1], abs(vecs[0, -1]) ** 2


def pair(w, b, mode):
    a = mp.sqrt(2) - 1
    even = mode is None
    def symbol(j):
        q = mp.pi * j / w
        den = 1 - 2 * a * mp.cos(q) + a*a
        return a * (1 - a*a) / den, 2 * a*a * mp.sin(q) / den
    # A singly occupied pair cannot also hold a double occupancy.
    pairs = [symbol(j) for j in range(1 if even else 2, w, 2)
             if even or j != 2 * mode]
    scale = (1 + a**w) if even else (1 - a**w) * symbol(2 * mode)[0]
    sets = [s for l in range(b + 1) for s in itertools.combinations(range(len(pairs)), l)]
    loc = {s: i for i, s in enumerate(sets)}
    # P=L diag(prod k_j^2) L^T. Store only the strictly lower entries of L.
    off, diag = [], []
    for i, s in enumerate(sets):
        diag.append(mp.fprod(pairs[j][0] ** 2 for j in s))
        for l in range(len(s)):
            for h in itertools.combinations(s, l):
                off.append((i, loc[h], mp.fprod(pairs[j][1] for j in s if j not in h)))

    def apply(x):
        tmp = x.copy()
        for i, j, v in off:
            tmp[j] += v * x[i]
        z = [d * y for d, y in zip(diag, tmp)]
        y = z.copy()
        for i, j, v in off:
            y[i] += v * z[j]
        return y

    tol = mp.mpf(CONFIG['tolerance'])
    x = [mp.mpf(1)] * len(sets)
    for it in range(1, CONFIG['iterations'] + 1):
        if time.process_time() > CONFIG['cpu_seconds'] - 1:
            raise TimeoutError('CPU limit')
        y = apply(x)
        quot = [v / u for u, v in zip(x, y)]
        lo, hi = min(quot), max(quot)
        root = (lo + hi) / 2
        residual = (hi - lo) / (2 * root)
        if residual < tol:
            return scale * root, x[0]**2 / mp.fdot(x, x), dict(
                dimension=len(sets), steps=it, residual=mp.nstr(residual, 15))
        x = [v / y[0] for v in y]
    raise ArithmeticError('pair iteration did not converge')


def job(w, b, rec):
    a = mp.sqrt(2) - 1
    modes = [None] + CONFIG['momenta']
    if w in CONFIG['dense_smoke']:
        reference = [dense(w, b, m) for m in modes]
        rec['dense'] = [[float(x), float(y)] for x, y in reference]
    values = [pair(w, b, m) for m in modes]
    rec['blocks'] = [dict(mode=m, root=mp.nstr(x, 70), overlap=mp.nstr(y, 70), **info)
                     for m, (x, y, info) in zip(modes, values)]
    if 'dense' in rec:
        rec['dense_error'] = float(max(abs(float(v) - d)
            for row, ref in zip(values, reference) for v, d in zip(row[:2], ref)))
        assert rec['dense_error'] < 1e-10
    gaps = [mp.log(values[0][0] / val[0]) for val in values[1:]]
    ratios = [val[1] / values[0][1] for val in values[1:]]
    rec.update(gaps=[mp.nstr(g, 50) for g in gaps],
               weights=[mp.nstr(z, 50) for z in ratios],
               scaled_first=mp.nstr(w*w*gaps[1]*(1-a)**2/(4*mp.pi**2*a), 50))
    assert gaps[1] > gaps[0] > 0
    if b == 0:
        assert abs(gaps[0] - mp.log((1 + a**w) / (1 - a**w))) < mp.mpf('1e-65')
        assert ratios == [1, 1]


def main():
    start = time.time()
    mp.mp.dps = DIGITS
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    rows = out / 'raw.jsonl'
    jobs = list(itertools.product(CONFIG['widths'], CONFIG['levels']))
    failed = skipped = 0
    why = 'all jobs'
    fingerprints = {str(p.relative_to(ROOT)): digest(p)
                    for p in [SPEC, Path(__file__).resolve()]}
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    with rows.open('x') as f:
        for w, b in jobs:
            r = dict(w=w, b=b)
            if failed:
                skipped += 1
                r.update(status='skipped', reason=why)
            else:
                try:
                    job(w, b, r)
                    r['status'] = 'completed'
                except Exception as err:
                    why = repr(err)
                    failed += 1
                    r.update(status='failed', reason=traceback.format_exc())
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print(w, b, r['status'], r.get('gaps', r.get('reason')), flush=True)
    end = time.time()
    info = dict(run_id=out.name, task_id='P3-cylinder', command=[sys.executable, *sys.argv],
                start=start, end=end, resources=dict(wall_seconds=end-start,
                cpu_seconds=time.process_time(), peak_kib=resource.getrusage(0).ru_maxrss),
                environment=[platform.platform(), sys.version, np.__version__, mp.__version__],
                commit=commit, fingerprints=fingerprints, scheduled=len(jobs),
                completed=len(jobs)-failed-skipped, failed=failed, skipped=skipped,
                accepted=0, abstained=0, status='incomplete' if failed else 'completed',
                stop_reason=why, outputs={str(rows): digest(rows)}, log=str(out/'summary.json'))
    with (out/'summary.json').open('x') as f:
        json.dump(info, f, indent=2)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
