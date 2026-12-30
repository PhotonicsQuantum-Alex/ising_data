"""Render a paragraph from the registered tower data to stdout."""
import hashlib
import json
import math
from pathlib import Path

base = Path(__file__).resolve().parent
info = json.loads((base/'runtime.json').read_text())
for path,digest in info['outputs'].items():
    assert hashlib.sha256((base/path).read_bytes()).hexdigest() == digest
rows = [json.loads(x) for x in (base/'raw.jsonl').read_text().splitlines()]
thresholds = json.loads((base/'threshold.json').read_text())
assert len(rows) == info['scheduled'] == info['completed']
assert all(thresholds[str(w)]['first'] == thresholds[str(w)]['all'] == (1 if w<=6 else 2)
           for w in range(2,13))
err = next(row['relative'][0] for row in rows if row['width']==12 and row['b']==2)
scaled = rows[-1]['scaled']
assert rows[-1]['width']==64 and rows[-1]['b']==1
t = math.sqrt(2)-1
limit = t*math.pi**2/(1-t)**2
print(r'\paragraph{Finite-width checks at isotropic criticality.}')
print(r'We formed both occupation blocks for every $2\le W\le12$ and $0\le b\le\lfloor W/2\rfloor$. '
      r'We compared the logarithms of the ratios of the largest even eigenvalue to the three largest odd eigenvalues (two at $W=2$) with the corresponding unrestricted gaps. '
      r'The smallest $b$ giving at most $5\%$ relative error simultaneously in all available gaps was one for $W=2$ through $6$ and two for $W=7$ through $12$. '
      rf'At $W=12$, $b=2$ gave ${100*err:.2f}\%$ error in the first gap. '
      rf'At $b=1$ a matrix-free calculation at $W=64$ gave $W^2$ times the first three gaps as $({scaled[0]:.3f},{scaled[1]:.3f},{scaled[2]:.3f})$. '
      rf'The first value still exceeds its limit ${limit:.3f}$ by ${100*(scaled[0]/limit-1):.1f}\%$. '
      r'These finite widths do not establish a growth law for the cutoff required at fixed accuracy.')
