from width import base,cfg
import numpy as np
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def critical_panel(ax):
    data, failed = {}, []
    for sub in ('.', 'extension', 'recovery', 'recheck'):
        folder = base/'critical1'/sub
        raw = (folder/'raw.jsonl').read_bytes()
        meta = json.loads((folder/'runtime.json').read_text())
        assert hashlib.sha256(raw).hexdigest() == meta['sha256']
        for row in map(json.loads, raw.splitlines()):
            key = row['width'], row['b']
            if row['status'] != 'completed':
                failed.append(key)
                continue
            if key in data:
                assert abs(row['scaled'] - data[key]['scaled']) < 1.e-8
            data[key] = row
    assert len(data) == 20 and all(key in data for key in failed)
    print('critical sweep', len(data), 'unique cells, recovered failures', failed)
    widths = sorted({w for w, b in data})
    zero = [data.get((w, 1), data.get((w, 2)))['level0']*w*w for w in widths]
    ax.set_xlim(3.5, 145)
    ax.set_ylim(0, 26)
    ax.axvspan(32, ax.get_xlim()[1], color='#e9eef4', zorder=0)
    ax.text(68, 23.9, 'Exploratory', ha='center', fontsize=7, color='#425673')
    ax.plot(widths, zero, 's-', c='#c85416', ms=3, lw=1.2, label='$b=0$')
    for b, marker, color in [(1, '^', '#158577'), (2, 'D', '#8d5f9d')]:
        w, scaled = zip(*sorted((w, row['scaled']) for (w, level), row in data.items()
                                if level == b))
        ax.plot(w, scaled, marker+'-', c=color, ms=3, lw=1.2, label=f'$b={b}$')
        print('level', b, 'sample maximum', w[np.argmax(scaled)], max(scaled),
              'W=48', data[48,b]['scaled'], 'endpoint', w[-1], scaled[-1])
    ac = np.sqrt(2)-1
    ax.axhline(np.pi**2*ac/(1-ac)**2, ls='--', lw=1, color='.35',
               label='Limit', zorder=1)
    ax.legend(loc='lower center', frameon=False, fontsize=7, ncol=4,
              handlelength=1.6, columnspacing=1, handletextpad=.4, borderpad=.1)


def render():
    src=base/'width1'
    rows=[json.loads(l) for l in (src/'width.jsonl').read_text().splitlines()]
    assert len(rows)==40
    fig,grid=plt.subplots(2,2,figsize=(7.3,4.3))
    axes=grid.flat
    for ax in axes:
        ax.set_xscale('log', base=2)
    axes[0].set_yscale('log')
    axes[1].set_yscale('log')
    for i, beta in enumerate(cfg['betas']):
        group=[d for d in rows if d['x']==beta]
        w=np.array([d['width'] for d in group])
        exact=np.array([d['gamma'] if d['gamma'] is not None else np.nan for d in group])
        approx=np.array([d['level0'] for d in group])
        if i<2:
            assert np.all(exact > approx)
            axes[0].plot(w,exact-approx,['o-', '^-'][i],c=['#276b91','#158577'][i],
                         ms=3,lw=1.2,label=rf'$\beta={beta:g}$')
            continue
        ax=axes[i-1]
        ax.plot(w,exact,'o-',ms=3,c='#276b91',lw=1.2,label='Full')
        ax.plot(w,approx,'s-',ms=3,c='#c85416',lw=1.2,label='$b=0$')
        if i==2:
            print(w[-1]*exact[-1],w[-1]**2*approx[-1])
        else:
            ax.axhline(0,ls=':',lw=.8,c='.4',zorder=1)
            last=np.flatnonzero(np.isfinite(exact))[-1]
            assert w[last]==64 and all(d['alpha'] <= 1+1.e-13 for d in group[last+1:])
            ax.annotate(f'Last resolved, $W={w[last]}$', (w[last], exact[last]),
                        xytext=(8,20), textcoords='offset points', color='#276b91',
                        arrowprops=dict(arrowstyle='->',color='#276b91',lw=.8),
                        fontsize=7)
    critical_panel(axes[3])
    titles=[r'(a) Rate loss $\gamma-\gamma_0$', r'(b) Decay rate at $\beta_c$',
            r'(c) Decay rate at $\beta=0.48$', r'(d) Scaled rate $W^2\gamma_b$ at $\beta_c$']
    for i,(ax,title) in enumerate(zip(grid.flat,titles)):
        ax.set_title(title,fontsize=9)
        if i<3:
            ax.legend(loc='upper right',frameon=False,fontsize=7)
        ax.set_xlabel('Width $W$',fontsize=8)
        ticks=[4,16,64,256,1024,2048] if i<3 else [4,8,16,32,64,128]
        ax.set_xticks(ticks,ticks)
        ax.tick_params(labelsize=7)
    fig.tight_layout(pad=.5, w_pad=1, h_pad=.8)
    fig.savefig(base.parents[1]/'paper/generated/width.pdf',metadata={'CreationDate':None})
    scans=[json.loads(l) for l in (src/'angular.jsonl').read_text().splitlines()]
    assert len(scans)==108
    err=np.array([d['rates'][-1]-x for d in scans for x in d['rates'][:-1]])
    print('jacobi',max(abs(d['gamma']-d['rates'][-1]) for d in scans if d['gamma']))
    print('mask comparisons',len(err),sum(err>1e-12),min(err))
    print('missing',sum(d['gamma'] is None for d in scans))
    assert min(err)>-1.e-12

if __name__=='__main__':
    render()
