"""Render tower_data.tex to stdout from tower1 and reflection1."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parent
info = json.loads((base/'runtime.json').read_text())
raw = base/'raw.jsonl'
assert info['outputs'][raw.name] == hashlib.sha256(raw.read_bytes()).hexdigest()
rows = list(map(json.loads,raw.read_text().splitlines()))
assert [x['width'] for x in rows] == [4,8,12,64]
assert all(x['status']=='completed' and x['signs']==[1,-1,1] for x in rows)
assert max(x['tower_error'] for x in rows)<2e-15
assert max(max(b['residual']) for x in rows for b in x['blocks'])<1e-13
assert max(max(x['direct_error'],b['direct_error']) for x in rows[:3] for b in x['blocks'])<3e-15
subprocess.run([sys.executable,str(base.parent/'tower1/report.py')],check=True)
print()
print(r'\paragraph{Spatial reflection check.}')
print(r'The all-ones start in \texttt{critical1} was used only for Perron roots. '
      r'In \texttt{tower1}, iterative solves used standard normal starts with seed $9182+100W+2b+r$ in occupation parity $r$. '
      r'An all-ones start has zero overlap with reflection-odd modes. '
      r'At $b=1$ and $W=4,8,12,64$, we therefore split the odd occupation space into normalized sums and differences of each mask and its reversal. '
      r'We computed three roots per block with standard normal starts (seeds $73000+2W$ and $73001+2W$, respectively). '
      r'The three largest roots after merging had reflection signs $(+,-,+)$ at every width and agreed with the unsplit roots to relative error below $2\times10^{-15}$. '
      r'All 24 eigenvectors lifted to the odd occupation space had relative residual $\|Tv-\lambda v\|_2/|\lambda|<10^{-13}$ for unit $v$. '
      r'At $W=4,8,12$, direct dense diagonalization confirmed the signs and agreed with the block and merged roots within $3\times10^{-15}$ in relative error.')
