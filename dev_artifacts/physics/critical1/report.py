"""Render the critical spectrum check from all four preserved raw sweeps."""
import json, hashlib
from pathlib import Path
folder=Path(__file__).resolve().parent
data={}; errs=[]; res=[]; cpu=0.; peak=0
for sub in ('.','extension','recovery','recheck'):
    p=folder/sub
    meta=json.loads((p/'runtime.json').read_text())
    assert hashlib.sha256((p/'raw.jsonl').read_bytes()).hexdigest()==meta['sha256']
    cpu+=meta['cpu']; peak=max(peak,meta['peak_KiB'])
    for row in map(json.loads,(p/'raw.jsonl').read_text().splitlines()):
        if row['status']!='completed':
            continue
        key=(row['width'],row['b'])
        if key in data:
            assert abs(row['scaled']-data[key]['scaled'])<1.e-8
        data[key]=row
        for parity in ('even','odd'):
            res.append(row[parity]['residual'])
            if 'dense_error' in row[parity]:
                errs.append(row[parity]['dense_error'])
print(cpu,peak,max(errs),max(res))
rows=[]
for w in sorted(set(k[0] for k in data)):
    d=data.get((w,1),data.get((w,2)))
    cells=[str(w),f"{d['level0']*w*w:.3f}"]
    cells+=[f"{data[w,b]['scaled']:.3f}" if (w,b) in data else '--' for b in [1,2]]
    rows.append(' & '.join(cells)+r'\\')
tex=r"""
\paragraph{Critical numerical check.}
At $a=t=\sqrt{2}-1$ we applied (N.2) without forming a dense transfer. The exterior exponential terminates after $b$ pair insertions. To apply $\Gamma(K)$, factor $K=FDF^\top$ with $F_{ij}=a^{i-j}$ for $i\ge j$ and zero otherwise, $D_{11}=t$, $D_{jj}=t(1-a^2)$ for $j>1$. The ascending sequence of adjacent row additions with multiplier $a$ applies $F$. On masks each addition moves a particle one step into a vacant site. We used double precision and symmetric Lanczos iteration from the all-ones vector. The largest relative eigenpair residual was RESIDUAL. Direct dense enumeration at $W=4,8$ agreed in relative root error to DENSE.

\begin{center}
\begin{tabular}{rrrr}
\toprule
$W$ & $W^2\gamma_0$ & $W^2\gamma_1$ & $W^2\gamma_2$\\
\midrule
ROWS
\bottomrule
\end{tabular}
\end{center}

Both higher cutoffs overshoot the limiting coefficient $11.91$ before turning down. Neither has reached it at the largest tested width. Dashes indicate untested combinations. We use the convention that every sampled width above 32 is exploratory; the convention is stated here once and applies to the corresponding tables and figures. Two mask overflows and a failed dense index conversion were retained and rerun with arbitrary-precision masks and integer array indices. Tiny computed eigenvector entries sometimes change sign, so componentwise ratio bounds are unreliable at large widths.
"""
def sci(f):
    m,e=f'{f:.3e}'.split('e')
    return '$'+m+r'\times10^{'+str(int(e))+'}$'
print(tex.replace('ROWS','\n'.join(rows)).replace('RESIDUAL',sci(max(res))).replace('DENSE',sci(max(errs))))
