"""Pressure and conjugate field in Supplement I A.16, at fixed transverse coupling."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mpmath as mp
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'dev_artifacts/physics'
A = math.sqrt(2) - 1
V = -math.asinh(1.)
MU = (2-math.sqrt(2))/4


def point(delta):
    w = V - delta
    def integrand(x, derivative):
        # f-1 in a form that retains small angles at criticality.
        s = 2*math.sin(x/2)**2
        h = 2*math.sinh(delta/2)**2 - math.sinh(w)*s
        if derivative:
            return (-math.sinh(delta)-math.cosh(w)*s)/math.sqrt(h*(2+h))
        return 2*math.asinh(math.sqrt(h/2))

    def integral(derivative):
        val, err = quad(integrand, 0, math.pi, args=(derivative,),
                        epsabs=1e-13, epsrel=1e-13, limit=150)
        assert err < 1e-11
        return val/(2*math.pi)

    pressure = (w + math.log1p(-A*A))/2 + integral(False)
    return pressure, .5 + integral(True)


def check(delta):
    with mp.workdps(40):
        a = mp.sqrt(2)-1
        w = mp.log(a)-delta
        def integrand(x, derivative):
            f = mp.sqrt(2)*mp.cosh(w) + mp.sinh(w)*mp.cos(x)
            if derivative:
                return (mp.sqrt(2)*mp.sinh(w)+mp.cosh(w)*mp.cos(x))/mp.sqrt(f*f-1)
            return mp.acosh(f)
        estimates = point(delta)
        errors = []
        for i, offset in enumerate([(w+mp.log(1-a*a))/2, mp.mpf('.5')]):
            ref = offset + mp.quad(lambda x: integrand(x, i), [0, delta, mp.pi])/(2*mp.pi)
            errors.append(float(abs(ref-estimates[i])))
        print(delta, errors, flush=True)
        assert max(errors) < 1e-11


def main():
    cfg = json.loads((BASE/'pressure_spec.json').read_text())
    for delta in cfg['pilot_deltas']:
        check(delta)
    full, mean = point(0)
    assert abs(mean-MU) < 1e-13
    n = cfg['points']
    rows = []
    for i in range(n-1, 0, -1):
        delta = cfg['max_delta']*(i/(n-1))**2
        p, d = point(delta)
        rows.append((d, p+delta*d, delta))
    rows.extend([(MU, full, 0.), (cfg['density_end'], full, 0.)])
    assert all(a[0] < b[0] and a[1] <= b[1] for a,b in zip(rows, rows[1:]))
    assert rows[0][0] > 0 and rows[0][1] > 0
    with (BASE/'analysis/pressure.csv').open('w', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['density', 'pressure', 'gain'])
        writer.writerow([0, 0, ''])
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.36), layout='constrained')
    d, p, g = map(list, zip(*rows))
    axes[0].plot([0]+d, [0]+p, lw=2, color='#24507a')
    axes[1].plot(d, g, lw=2, color='#b14a1c')
    axes[0].set_ylabel(r'Pressure $P_v(d)$')
    axes[1].set_ylabel(r"Marginal gain $P_v'(d)$")
    for ax in axes:
        ax.axvline(MU, color='#333333', ls='--', lw=1)
        ax.axvspan(MU, d[-1], color='#e3f2ee', zorder=-1)
        ax.set(xlim=(0, d[-1]), xlabel=r'Occupation cap $d$')
        ax.set_xticks([0, .05, .10, MU, .19], ['0', '0.05', '0.10', r'$\mu$', '0.19'])
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.tick_params(labelsize=9)
    fig.savefig(ROOT/'paper/generated/pressure.pdf', metadata={'CreationDate': None})
    plt.close(fig)
    print('points', len(rows)+1, 'full', full, 'mean', mean, 'first', rows[0])


if __name__ == '__main__':
    main()
