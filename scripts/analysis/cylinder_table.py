"""Print the A.9 numerical check from the archived critical cylinder measurements."""
import hashlib
import json
import math
from pathlib import Path
import sys

base = Path(__file__).resolve().parents[2] / 'dev_artifacts/physics'
run = Path(sys.argv[1]) if len(sys.argv) > 1 else base / 'cylinder1'
summary = json.loads((run / 'summary.json').read_text())
raw = (run / 'raw.jsonl').read_bytes()
assert summary['status'] == 'completed'
assert hashlib.sha256(raw).hexdigest() in summary['outputs'].values()
rows = [json.loads(line) for line in raw.splitlines()]
assert len(rows) == 21 and all(r['status'] == 'completed' for r in rows)
dense = [r['dense_error'] for r in rows if 'dense_error' in r]
assert len(dense) == 6 and max(dense) < 1e-10
assert max(float(v['residual']) for row in rows for v in row['blocks']) < 1e-60

dense_ceiling = math.ceil(max(dense)*1e17)/100
print(r"""\paragraph{Resolving the cylinder's constant mode.}
At isotropic criticality we evaluated the three Fourier pair matrices of A.9 for each width and level in Table~\ref{tab:cylinder}. The even grid is antiperiodic. The periodic odd grid has a single occupied mode $q_l=2\pi l/W$, $l=0,1$. We report the leading roots coupled to the normalized singleton Fourier states. Put $\gamma_l=\log(\Lambda_0/\Lambda_1(q_l))$ here, and divide each squared singleton Fourier overlap by the squared even vacuum overlap to obtain $R_l$. At large $M$, $R_l$ multiplies $e^{-(M+1)\gamma_l}$ in the leading Fourier term of $tW\tau_b^{\rm cyl}$, separately for each momentum.

We used 80 decimal digits in \texttt{mpmath}. On subsets containing at most $b$ full pairs, triangular factors apply the product of the local matrices in A.9. Starting with unit entries, we iterated until the relative half-range of the component ratios $(Pv)_i/v_i$, measured against their midrange, was below $10^{-60}$ in all 63 blocks. The smallest and largest ratios bracket the Perron root in exact arithmetic. We also computed the roots and squared overlaps independently at $W=6,8$ by enumerating all transverse edge subsets in the site basis and diagonalizing the dense parity matrices, projecting the odd sector onto translation modes. Absolute discrepancies were at most $"""+f"{dense_ceiling:.2f}"+r"""\times10^{-15}$.

\begin{table}[ht]
\centering\small\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}rrrrrrr@{}}
\toprule
$W$ & $b$ & $\gamma_0$ & $\gamma_1$ & $S_1$ & $R_0$ & $R_1$\\
\midrule""")
for r in rows:
    g0, g1 = map(float, r['gaps'])
    r0, r1 = map(float, r['weights'])
    m, e = f'{g0:.2e}'.split('e')
    value = f'{g0:.4f}' if g0 >= .01 else '$' + rf'{m}\times10^{{{int(e)}}}$'
    if r['b'] == 0 and r['w'] > 6:
        print(r'\addlinespace[2pt]')
    print(f"{r['w']} & {r['b']} & {value} & {g1:.4f} & {float(r['scaled_first']):.3f} & {r0:.4f} & {r1:.4f}" + r' \\')
print(r"""\bottomrule
\end{tabular}
\caption{Critical cylinder gaps and endpoint weights. The scaled gap $S_1=W^2\gamma_1/(4\pi^2\mathcal D)$ and both weight ratios tend to one at fixed $b$. Values near unity are rounded.}
\label{tab:cylinder}
\end{table}""")
r = rows[-1]
gap_ceiling = math.ceil(float(r['gaps'][0])*1e7)/10
print(rf"""
The separation of scales is visible well before the first nonconstant mode reaches its limiting coefficient. At $W={r['w']}$ and $b={r['b']}$, the constant mode has a gap at most $"""+f"{gap_ceiling:.1f}"+rf"""\times10^{{-6}}$, while $S_1$ is still {float(r['scaled_first']):.2f} and $R_1$ exceeds unity by {100*(float(r['weights'][1])-1):.1f}\%. Higher precision values are in \texttt{{cylinder1}}.""")
