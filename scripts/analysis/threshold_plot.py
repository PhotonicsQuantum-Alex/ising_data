"""Render the two PRL figures from saved transfer records and cap aggregates."""
from pathlib import Path

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, BLUE, RED, GREEN, GRAY = '#191919', '#1459A5', '#BB3528', '#247B68', '#777777'
COLORS = (BLUE, RED, GREEN, '#805190')
MARKS = ('o', 's', '^', 'D')


def style(ax, label):
    ax.set_xlabel(label)
    ax.grid(axis='y', alpha=.12, lw=.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def render(base, target):
    phys = base.parent
    caps = pd.read_csv(base/'caps.csv')
    mins = pd.read_csv(base/'cap_min.csv')
    iso = caps[caps.s == 1]
    tab = mins[mins.s == 1]
    mu = (2-np.sqrt(2))/4
    assert len(iso) == 117 and len(tab) == 13
    with plt.rc_context({
            'font.size': 7.6, 'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
            'pdf.fonttype': 42, 'axes.labelsize': 8.1, 'axes.titlesize': 8.1,
            'lines.linewidth': 1.05, 'lines.markersize': 3.6,
            'legend.fontsize': 6.8, 'legend.handlelength': 1.2,
            'legend.handletextpad': .35, 'legend.columnspacing': .8,
            'axes.linewidth': .55, 'xtick.direction': 'in', 'ytick.direction': 'in'}):
        fig, (a0,a1,a2) = plt.subplots(1,3,figsize=(7.08,1.97),layout='constrained')

        # (a) geometry schematic
        a0.axis('off')
        a0.set_title(r'(a)  Cap $b=1$', loc='left')
        for y, color, label, xs, ys in [
                (4, BLUE, 'Even', [1,4,4,1,1], [0,0,2,2,0]),
                (0, INK, 'Odd', [0,4,4,1,1,5], [0,0,1,1,2,2])]:
            for x in range(6):
                a0.plot([x,x], [y,y+2], color='.82', lw=.6)
            for row in range(3):
                a0.plot([0,5], [y+row]*2, color='.82', lw=.6)
            a0.plot(xs, np.array(ys)+y, color=color, lw=1.65)
            a0.plot([2.5]*2, [y-.38,y+2.38], '--', color=RED)
            hits = [0,2] if y else [0,1,2]
            a0.scatter([2.5]*len(hits),np.array(hits)+y,s=13,color=RED,
                       edgecolor='white',linewidth=.4,zorder=4)
            a0.text(-.38,y+1,label+'\n'+rf'$N={len(hits)}$',ha='right',va='center')
        a0.plot([0,5],[0,2],'D',color=INK,ms=4.5)
        a0.annotate('',xy=(5.45,6.3),xytext=(5.45,3.7),
                    arrowprops=dict(arrowstyle='<->',lw=.7))
        a0.text(5.65,5,'$W$',va='center')
        a0.annotate('',xy=(5,-.85),xytext=(0,-.85),
                    arrowprops=dict(arrowstyle='->',lw=.8))
        a0.text(2.5,-1.02,'Transfer direction',ha='center',va='top')
        a0.set(xlim=(-1.95,6.55),ylim=(-1.85,6.5))

        w = tab.w.to_numpy()
        for j, tol in enumerate((1,5,10)):
            a1.plot(w, 2*tab[f'b{tol}']/w, MARKS[j],
                    mfc='none' if j < 2 else COLORS[j], color=COLORS[j],
                    ms=[6.3,4,2.8][j], label=f'{tol}%')
        a1.set(xticks=[4,12,20,28], ylabel=r'$2b_{\min}/W$')
        style(a1,'Strip width $W$')
        a1.set_title('(b)  Minimum cap density',loc='left')
        a1.plot(w,tab.m/w,'x',color=GRAY,label=r'$\langle N\rangle/W$')
        a1.axhline(mu,color=INK,ls=':',label=r'$\mu$')
        a1.set_ylim(0,.9)
        a1.legend(ncol=3,loc='upper right',frameon=False,borderpad=.05)
        a2.axhline(.95,ls='--',c=INK,lw=.8)
        for j,width in enumerate((12,16,22,28)):
            v = iso[iso.w == width].sort_values('b')
            a2.plot(v.d,v.ratio,marker=MARKS[j],color=COLORS[j],ms=3.6,
                    mfc='white' if j in (0,3) else COLORS[j],
                    ls=['-','--','-.',':'][j],label=str(width))
        a2.legend(title='$W$',ncol=2,loc='lower right',frameon=False)
        a2.set(ylabel=r'$\gamma_b/\gamma$',ylim=(.15,1.06))
        style(a2,r'Cap density $2b/W$')
        a2.set_title('(c)  Spectral recovery',loc='left')
        fig.savefig(target,metadata={'CreationDate':None})
        plt.close(fig)

        fig2,(g,a,e) = plt.subplots(1,3,figsize=(7.08,2.1),layout='constrained')
        rows = [json.loads(line) for line in (phys/'tower1/raw.jsonl').read_text().splitlines()]
        rows = sorted([r for r in rows if r.get('kind') == 'matrix_free'
                       and r.get('b') == 1],key=lambda r:r['width'])
        assert len(rows) == 8 and all(r['status']=='completed' for r in rows)
        data = pd.read_json(phys/'width1/width.jsonl',lines=True,precise_float=True)
        crit = data[np.isclose(data.x,np.arcsinh(1)/2)].sort_values('width')
        assert len(crit)==10 and crit.width.max()==2048
        g.loglog(crit.width,crit.gamma,'o-',color=INK,label='Unrestricted',ms=3)
        g.loglog(crit.width,crit.level0,'s--',color=BLUE,label='$b=0$',ms=3,mfc='white')
        g.loglog([r['width'] for r in rows],[r['gaps'][0] for r in rows],
                 '^-.',color=RED,label='$b=1$',ms=3)
        h = np.array([64.,1500.])
        g.plot(h,4/h,':',c=INK,lw=.9)
        g.plot(h,3/h**2,':',c=INK,lw=.9)
        g.text(220,.03,'$-1$')
        g.text(85,1.2e-5,'$-2$')
        g.set(xticks=[4,32,256,2048],xticklabels=[4,32,256,2048],ylabel='First gap')
        g.set_title('(a)  Gap scaling',loc='left')
        g.legend(loc='lower left',frameon=False,borderpad=.05)
        style(g,'Strip width $W$')
        for key,color,marks,lab in [('gaps',RED,'^v','$b=1$'),('exact',INK,'oD','Unrestricted')]:
            for j,mark in enumerate(marks,1):
                a.plot([r['width'] for r in rows],[r[key][j]/r[key][0] for r in rows],
                       marker=mark,color=color,ms=3.7,mfc='white' if j==1 else color,
                       ls='-' if j==1 else '--',label=lab if j==1 else None)
        for value in (3,4,5,9):
            a.axhline(value,color='.7',ls=':',lw=.7,zorder=0)
        a.set(ylabel='Gap ratio',xticks=[4,16,32,48,64],yticks=[3,4,5,7,9],ylim=(2.2,11.2))
        a.legend(ncol=2,loc='upper center',frameon=False,borderpad=.02)
        a.set_title('(b)  Odd spectrum',loc='left')
        style(a,'Strip width $W$')
        profile = [json.loads(r) for r in (phys/'profile1/raw.jsonl').read_text().splitlines()]
        win = [json.loads(r) for r in (phys/'window1/raw.jsonl').read_text().splitlines()]
        prof = {r['w']:r for r in profile if 'full_scaled' in r}
        mid = {r['w']:r for r in win if r['x']==0}
        widths = sorted(prof)
        assert len(widths)==6 and set(mid)==set(widths)
        short, long = [], []
        for width in widths:
            q = prof[width]['profiles'][1]
            short.append(q['1'][width//2-1]/q['exact'][width//2-1])
            long.append(mid[width]['1']/prof[width]['full_scaled'])
        assert round(short[-1],2)==4.14 and round(long[-1],-2)==8600
        e.semilogy(widths,short,'o-',color=INK,mfc='white',label='$M=W$')
        e.semilogy(widths,long,'^-',color=RED,label='$M=W^2/8$')
        e.set(ylabel=r'$\tau_1/\tau$',xticks=[8,24,40,56])
        e.legend(loc='upper left',frameon=False)
        e.set_title('(c)  Midpoint response',loc='left')
        style(e,'Strip width $W$')
        fig2.savefig(target.with_name('spectrum_and_resolvent.pdf'),metadata={'CreationDate':None})
        plt.close(fig2)


if __name__ == '__main__':
    render(Path('dev_artifacts/physics/analysis'),Path('paper/generated/threshold.pdf'))
