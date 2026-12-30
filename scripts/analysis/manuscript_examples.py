"""Reproduce the two numerical examples from the corresponding stored observations."""
from pathlib import Path
import math
import json
from layer_response import grid, transfer

root = Path(__file__).resolve().parents[2]
base = root/'dev_artifacts/physics'
out = root/'paper/generated'


def single(run, **criteria):
    rows = map(json.loads, (base/run/'raw.jsonl').read_text().splitlines())
    result, = (r for r in rows if all(r[k] == v for k, v in criteria.items()))
    assert result['status'] in ('ok', 'completed')
    return result


def scientific(x):
    mantissa, exponent = f'{x:.6e}'.split('e')
    return rf'{mantissa}\times10^{{{int(exponent)}}}'


r = single('window1', w=56, m=392, x=0)
upper = r['t']*r['w']*math.exp(-r['m']*r['gamma'])
full = single('profile1', w=r['w'])['full_scaled']
assert 0 < full <= upper < r['1']
(out/'window_example.tex').write_text(
    rf"At $W={r['w']}$ and $M={r['m']}$, the analytic bound $tW\tau\le tW e^{{-M\gamma}}$ "
    rf"has right side approximately ${scientific(upper)}$. "
    rf"With $b=1$ we obtain $tW\tau_1\simeq {r['1']:.7f}$, "
    rf"so the lower bound on $\tau_1/\tau$ evaluates to about {r['1']/upper:.2f}. "
    rf"Direct propagation gives $tW\tau\simeq {scientific(full)}$ "
    rf"and a ratio of about {r['1']/full:.2f} (Figure~\ref{{fig:window}}). "
    "These numerical evaluations use floating-point arithmetic.\n")

r = single('current_grid1', size=10, seed=2190100, beta=.24, ensemble='signed')
u,v,j = grid(r['size'], True, r['seed'])
assert list(zip(u[:2],v[:2])) == [(0,1), (0,10)]
assert math.isclose(transfer(r['size'],u,v,j,r['beta']), r['truth'], rel_tol=1e-12)
(out/'seed_example.tex').write_text(
    rf"For the signed $10\times10$ square with $i=0$ in \texttt{{current\_grid1}}, "
    rf"seed {r['seed']} gives {len(j)} bonds with $J_{{0,1}}\simeq {j[0]:.8f}$ "
    rf"and $J_{{0,10}}\simeq {j[1]:.8f}$. "
    rf"The unrestricted corner correlation at $\beta=0.24$ is ${scientific(r['truth'])}$." + "\n")
