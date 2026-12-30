"""Vector figures for the Ising article, from saved observations and replay tables."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

INK, BLUE, RED, GRAY = '#191919', '#1459A3', '#BB3526', '#666666'
LEVEL = (BLUE, RED, INK)
MULTI = (INK, BLUE, RED, '#805190')
MARK = ('s', '^', 'o', 'D')
MU = (2-np.sqrt(2))/4
RC = {
    'pdf.fonttype': 42, 'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 9, 'axes.labelsize': 10, 'axes.titlesize': 10,
    'text.color': INK, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
    'axes.linewidth': .65, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True, 'xtick.major.pad': 3, 'ytick.major.pad': 3,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'lines.linewidth': 1.05,
    'lines.markersize': 4, 'lines.markeredgewidth': .8,
    'legend.fontsize': 8.5, 'legend.handletextpad': .4, 'legend.handlelength': 1.65,
    'legend.columnspacing': 1, 'legend.frameon': False, 'legend.labelspacing': .25,
    'figure.constrained_layout.w_pad': .045, 'figure.constrained_layout.h_pad': .045,
}


def records(base, run):
    return [json.loads(line) for line in (base/run/'raw.jsonl').read_text().splitlines()]


def panels(nrows, ncols, height, titles, **kwargs):
    width = kwargs.pop('width',7.05)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), layout='constrained', **kwargs)
    for i, (ax, title) in enumerate(zip(axes.flat, titles, strict=True)):
        ax.set_title(f'({chr(97+i)})  {title}', loc='left', pad=4)
    return fig, list(axes.flat)


def save(fig, out, name):
    fig.savefig(out/(name+'.pdf'), metadata={'CreationDate': None})
    plt.close(fig)


def points(ax, x, y, i, label, **kwargs):
    style = dict(marker=MARK[i], color=LEVEL[i], label=label, ms=3.9,
                 mfc='white' if i == 0 else LEVEL[i], ls=['-', '--', '-.'][i])
    ax.plot(x, y, **(style | kwargs))


def cap_plots(base, out):
    table = pd.read_csv(base/'analysis/caps.csv')
    iso = table[table.s == 1]
    minima = pd.read_csv(base/'analysis/cap_min.csv')
    minima = minima[minima.s == 1]
    assert len(iso) == 117 and len(minima) == 13
    for long in (False, True):
        titles = ['First accurate cap', 'Gap recovery', 'Pressure loss']
        if long:
            titles = titles[:2] + ['Threshold offset', 'Offset from the mean', 'Pressure loss', 'Retained weight']
        if long:
            fig,axes = panels(3,2,6.45,titles)
        else:
            fig,pan = panels(2,3,3.55,['Even cut','Odd cut','Critical regimes']+titles,
                             height_ratios=[.65,1])
            crossings(pan[:3])
            axes = pan[3:]
        a, b = axes[:2]
        loss = axes[-2] if long else axes[2]
        for i, tol in enumerate([1, 5, 10]):
            a.plot(minima.w, 2*minima[f'b{tol}']/minima.w, 'os^'[i],
                   color=[BLUE, RED, INK][i], mfc='none' if i < 2 else INK,
                   ms=[6.3, 3.9, 2.5][i], label=f'{tol}%')
        a.plot(minima.w, minima.m/minima.w, 'x', color=GRAY, ms=4, label=r'$\langle N\rangle/W$')
        a.axhline(MU, color=INK, ls=':', label=r'$\mu$')
        a.set(xlabel='Strip width $W$', ylabel='Density', xticks=[4,12,20,28], ylim=(0,.9))
        a.legend(ncol=2, loc='upper right', handlelength=1, borderpad=.15,fontsize=8)
        for i,w in enumerate([12,16,22,28]):
            v = iso[iso.w == w]
            for ax, key in [(b,'d')] + ([(axes[2],'x1'),(axes[3],'x2')] if long else []):
                ax.plot(v[key], v.ratio, MARK[i], color=MULTI[i], label=str(w),
                        ms=4, mfc='white' if i in (0,3) else MULTI[i])
                ax.set(ylabel=r'$\gamma_b/\gamma$', ylim=(.15,1.06))
            for ax, key, y in [(loss,'logloss','wg')] + ([(axes[-1],'z','ratio')] if long else []):
                ax.plot(v[key],v[y], color=MULTI[i],marker=MARK[i],ls=['-','--','-.',':'][i],
                        ms=3.6, mfc='white' if i in (0,3) else MULTI[i])
        b.axvline(MU, ls=':', color=GRAY, zorder=0)
        b.set(xlabel=r'Cap density $2b/W$',xlim=(-.04,1.04) if long else (-.025,.67))
        b.legend(title='$W$',ncol=2,loc='lower right',handlelength=1)
        loss.set(xlabel=r'Even log-root loss $W\Delta_W$',ylabel=r'$W\gamma_b$')
        if long:
            axes[2].set(xlabel=r'$(2b-\mu W)/\sqrt{W\log W}$')
            axes[3].set(xlabel=r'$(2b-\langle N\rangle)/\sqrt{W}$')
            axes[5].set(xlabel=r'$G_0^{(b)}(W)/G_0(W)$',ylabel=r'$\gamma_b/\gamma$')
        save(fig,out,'caps' if long else 'threshold')

    moments = pd.DataFrame([r for r in records(base,'basis1') if r['s']])
    fig, (a,b,c,d) = panels(2,2,4.65,['Mean correction','Variance density','Critical scaling','Diffusive scaling'])
    for i,(s,g) in enumerate(moments.groupby('s')):
        for ax,key in [(a,g.centered),(b,g['var']/g.w)]:
            ax.set_xscale('log',base=2)
            points(ax,g.w,key,i,f'$S={s:g}$')
            ax.set_xticks([4,16,64,256,2048],[4,16,64,256,2048])
        b.axhline(g.var_limit.iloc[0],color=LEVEL[i],ls=':',lw=.85)
    a.set_ylabel(r'$\langle N\rangle-\mu W+(\log W)/(2\pi)$')
    b.set_ylabel(r'$\mathrm{Var}(N)/W$')
    a.legend(ncol=3,loc='lower right',fontsize=8)
    for i,(label,fn) in enumerate([('1',lambda w:1),(r'$\log W$',np.log),(r'$\sqrt{W}$',np.sqrt),
                                    (r'$W^{2/3}$',lambda w:w**(2/3))]):
        g = iso[iso.b==iso.w.map(lambda w:min(int(fn(w)),w//2))]
        for ax,key in [(c,'wg'),(d,'w2g')]:
            ax.plot(g.w,g[key],marker=MARK[i],color=MULTI[i],ls=['-','--','-.',':'][i],label=label)
    c.set_ylabel(r'$W\gamma_b$')
    d.set_ylabel(r'$W^2\gamma_b$')
    c.legend(ncol=2,loc='lower left')
    for ax in [a,b,c,d]:
        ax.set_xlabel('Width $W$')
    save(fig,out,'growth')


def profiles(base,out):
    rows = records(base,'profile1')
    assert len(rows)==9 and all(d['status']=='completed' for d in rows)
    full = {r['w']:r['full_scaled'] for r in rows if 'full_scaled' in r}
    fig,(a,b,c,amp) = panels(1,4,2.07,['Profile','Midpoint','Integrated','Long strip'])
    second,(d,e) = panels(1,2,2.26,['Midpoint enhancement','Integrated enhancement'])
    values = {}
    for key,i,label in [('exact',2,'Full'),('0',0,'$b=0$'),('1',1,'$b=1$')]:
        data = {r['w']:r['profiles'][1][key] for r in rows if key in r['profiles'][1]}
        x = sorted(data)
        points(a,np.arange(1,57)/56,np.array(data[56])*56,i,label,markevery=6)
        mid = np.array([w*data[w][w//2-1] for w in x])
        total = np.array([sum(data[w]) for w in x])
        for ax,y in [(b,mid),(c,total)]:
            points(ax,x,y,i,label)
        if key=='exact':
            values = {w:(v,h) for w,v,h in zip(x,mid,total)}
        else:
            for ax,y,k in [(d,mid,0),(e,total,1)]:
                points(ax,x,y/np.array([values[w][k] for w in x]),i,label)
                ax.set(xticks=x,xlabel='Width $W$',ylabel='Restricted / full')
                ax.legend(loc='upper left')
    a.set(xlabel=r'Position $s^\prime/W$',ylabel=r'$tW\tau$')
    for ax,lab in [(b,r'$tW\tau$'),(c,r'$\sum_{s^\prime}t\tau$')]:
        ax.set_xscale('log',base=2)
        ax.set_xticks([8,24,56,384],[8,24,56,384])
        ax.set(xlabel='Width $W$',ylabel=lab)
    for ax in (a,b,c):
        ax.set_ylim(bottom=0)
    b.legend(loc='upper right',fontsize=7.5,handlelength=1,borderpad=.15)
    profile = fig
    save(second,out,'enhancement')

    by = {(r['w'],r['x']):r for r in records(base,'window1')}
    widths = sorted(full)
    assert len(by)==18 and len(widths)==6
    mid = [by[w,0] for w in widths]
    fig,axes = panels(1,3,2.58,['Log distortion per site',r'Response ratio, $x=-1$',r'Response ratio, $x=1$'])
    for i in (0,1):
        k = str(i)
        bound = [(np.log(r[k]/(r['t']*r['w']))+r['m']*r['gamma'])/r['w'] for r in mid]
        actual = [np.log(r[k]/full[r['w']])/r['w'] for r in mid]
        assert np.all(np.array(actual)>=bound)
        points(amp,widths,actual,i,f'$b={i}$')
        for y,fill,ls,name in [(bound,LEVEL[i],'-','bound'),(actual,'white','--','actual')]:
            points(axes[0],widths,y,i,f'$b={i}$ {name}',mfc=fill,ls=ls,ms=4.5)
        for ax,x in zip(axes[1:],[-1,1]):
            points(ax,widths,[(by[w,x][k]/by[w,x]['t'])/(by[w,0][k]/by[w,0]['t'])
                              for w in widths],i,f'$b={i}$',ls='-',mfc=LEVEL[i])
    amp.set(xlabel='Width $W$',ylabel=r'$W^{-1}\log(\tau_b/\tau)$',xticks=[8,24,40,56])
    amp.axhline(np.pi/16,color=INK,ls=':',zorder=0)
    amp.set_ylim(-.01,.21)
    save(profile,out,'profile')
    for ax,lim in zip(axes,[np.pi/16,np.exp(-.5),np.exp(.5)]):
        ax.axhline(lim,color=INK,ls=':',zorder=0,label='Limit')
        ax.set(xticks=widths,xlabel='Width $W$')
        ax.margins(y=.09)
    handles, labels = axes[0].get_legend_handles_labels()
    assert len(labels)==5 and '$b=1$ actual' in labels
    fig.legend(handles,labels,loc='outside lower center',ncol=5,fontsize=8.8)
    save(fig,out,'window')


def spectrum(base,out):
    rows = sorted([r for r in records(base,'tower1') if r['kind']=='matrix_free' and r['b']==1],
                  key=lambda r:r['width'])
    assert len(rows)==8 and all(r['status']=='completed' for r in rows)
    assert np.allclose(np.array(rows[-1]['gaps'][1:3])/rows[-1]['gaps'][0],[3.968,8.810],atol=.0005)
    fig,ax = plt.subplots(figsize=(3.48,2.24),layout='constrained')
    for key,name,col,marks in [('gaps','$b=1$',RED,'^v'),('exact','Full',INK,'oD')]:
        for j,marker in enumerate(marks,1):
            ax.plot([r['width'] for r in rows],[r[key][j]/r[key][0] for r in rows],
                    marker=marker,color=col,ms=4,mfc='white' if j==1 else col,
                    ls='-' if j==1 else '--',label=f'{name}, $j={j+1}$')
    for ratio in (3,4,5,9):
        ax.axhline(ratio,ls=':',color=GRAY,lw=.75,zorder=0)
    ax.set(xticks=[4,12,24,32,48,64],yticks=[3,4,5,7,9],ylim=(2.45,9.7),
           xlabel='Width $W$',ylabel='Ratio to first gap')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2)
    save(fig,out,'odd_levels')

    width = pd.read_json(base/'width1/width.jsonl', lines=True,precise_float=True)
    assert len(width)==40
    fig,(a,b,c,d) = panels(2,2,4.7,['Disordered phase','Critical point',r'Ordered phase, $\beta=0.48$',
                                    'Critical point, fixed cap'])
    for ax in (a,b,c,d):
        ax.set_xscale('log',base=2)
        ticks=[4,16,64,256,2048] if ax!=d else [4,8,16,32,64,128]
        ax.set_xticks(ticks,ticks)
        ax.set_xlabel('Width $W$')
    for i,(beta,g) in enumerate(width.groupby('x')):
        if i<2:
            points(a,g.width,g.gamma-g.level0,i,rf'$\beta={beta:g}$')
        else:
            ax = b if i==2 else c
            points(ax,g.width,g.gamma,2,'Full',ls='-')
            points(ax,g.width,g.level0,0,'$b=0$')
    a.set(yscale='log',ylabel=r'$\gamma-\gamma_0$')
    b.set(yscale='log',ylabel='Log gap')
    c.set_ylabel('Log gap')
    assert g[g.gamma.notna()].width.max()==64
    c.axhline(0,ls=':',lw=.8,c=GRAY,zorder=0)
    c.annotate('Last resolved', (64,g[g.width==64].gamma.iloc[0]), xytext=(6,19),
               textcoords='offset points', arrowprops=dict(arrowstyle='->',color=INK,lw=.75))
    for ax in (a,b,c):
        ax.legend(loc='upper right')
    cells, failed = {}, set()
    for sub in ('.','extension','recovery','recheck'):
        for r in records(base,Path('critical1')/sub):
            key = r['width'],r['b']
            if r['status']=='completed':
                cells[key] = r
            else:
                failed.add(key)
    assert len(cells)==20 and failed<=cells.keys()
    d.set(xlim=(3.5,145),ylim=(0,26),ylabel=r'$W^2\gamma_b$')
    d.axvspan(32,145,color='.94',zorder=0)
    d.text(68,23.2,'Exploratory',ha='center')
    w = sorted({i for i,j in cells})
    points(d,w,[cells.get((i,1),cells.get((i,2)))['level0']*i*i for i in w],0,'$b=0$')
    for i in (1,2):
        x,y = zip(*sorted((w,r['scaled']) for (w,k),r in cells.items() if i==k))
        points(d,x,y,i,f'$b={i}$')
    t = np.sqrt(2)-1
    d.axhline(np.pi**2*t/(1-t)**2,ls=':',color=GRAY,label='Limit')
    d.legend(loc='lower center',ncol=4,handlelength=1.35,columnspacing=.8)
    save(fig,out,'width')

    rows = records(base,'endpoints1')
    assert len(rows)==16 and all(r['status']=='completed' for r in rows)
    gap = width[(width.width==32)&(abs(width.x-np.arcsinh(1)/2)<1e-12)].gamma.item()
    titles = ['Midpoint','Quarter point','Quarter to midpoint']
    fig,axes = panels(2,3,4.1,titles*2,sharey='row',width=6.6)
    for i,(x,y) in enumerate([(.5,.5),(.25,.25),(.25,.5)]):
        a,b = axes[i],axes[i+3]
        def entries(r):
            return [d for d in r['data'] if (d['x'],d['y'])==(x,y)]
        ref = entries(rows[0])
        u = np.array([d['u'] for d in ref])
        a.plot(u,[d['limit'] for d in ref],ls='--',color=INK,label='Heat kernel')
        a.plot(u,32*t*np.exp(-1024*u*gap),color=GRAY,ls=':',lw=1.5,label='Full upper bound')
        b.axhline(ref[2]['limit'],ls='--',color=INK)
        for k in range(3):
            data = {r['w']:entries(r) for r in rows if r['b']==k}
            assert u[2]==.125
            points(a,u,[d['scaled'] for d in data[32]],k,f'$b={k}$',ls='-')
            points(b,sorted(data),[data[w][2]['scaled'] for w in sorted(data)],k,f'$b={k}$',ls='-')
        a.set_xlabel('$M/W^2$')
        a.set_xticks([.0625,.125,.1875,.25],['1/16','1/8','3/16','1/4'])
        b.set(xlabel='Width $W$',xticks=[8,16,24,32,48,56])
        for ax in [a,b]:
            ax.set_ylim(bottom=-.018)
    axes[0].set_ylabel(r'$t W\tau_b$ at $W=32$')
    axes[3].set_ylabel(r'$t W\tau_b$ at $M/W^2=1/8$')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc='outside lower center')
    save(fig,out,'endpoints')


def geometry(base,out):
    df = pd.read_csv(base/'analysis/decay.csv')
    fig,(a,b,c) = panels(1,3,2.45,['Path $P_8$',r'Square $3\times 3$',r'Gap shift at $b=1$'])
    for ax,shape in [(a,'8x1'),(b,'3x3')]:
        for k in range(3):
            group = df[(df['shape']==shape)&(df.b==k)&(df.beta==.24)].sort_values('M')
            points(ax,group.M,group.logbias,k,f'$b={k}$')
        ax.axhline(0,c=GRAY,lw=.75,ls=':',zorder=0)
        ax.set_xscale('log',base=2)
        ax.set_xticks(group.M,group.M)
        ax.set_xlabel('Separation $M$')
    a.set_ylabel(r'$\log(\tau_b/\tau)$')
    a.legend(loc='upper left')
    keys = []
    for shape,col,mark,label in [('8x1',BLUE,'o',r'$P_8$'),('3x3',RED,'s',r'$3\times3$')]:
        g = df[(df['shape']==shape)&(df.b==1)&(df.M==8)].sort_values('beta')
        shifts,beta = g['shift'].to_numpy(),g.beta.to_numpy()
        for j in range(1,len(beta)):
            if shifts[j-1]*shifts[j]>0:
                c.plot(beta[j-1:j+1],abs(shifts[j-1:j+1]),color=col)
        for x,y in zip(beta,shifts):
            c.plot(x,abs(y),marker=mark,ms=4.5,mec=col,mew=1,mfc=col if y>0 else 'white',zorder=3)
        keys.append(Line2D([],[],color=col,marker=mark,mfc='white',label=label))
    c.set(yscale='log',ylim=(4e-8,1),xlabel=r'Inverse temperature $\beta$',ylabel=r'$|\gamma_1-\gamma|$')
    c.set_xticks(beta,[f'{x:.2f}' for x in beta])
    c.margins(x=.09)
    c.add_artist(c.legend(handles=keys,loc='upper left'))
    c.legend(handles=[Line2D([],[],color=INK,marker='o',mfc=fill,ls='none',label=lab)
                      for fill,lab in [(INK,'Positive'),('white','Negative')]],loc='lower right')
    save(fig,out,'decay')

    data = pd.read_csv(base/'analysis/pressure.csv')
    fig,(a,b) = panels(1,2,1.85,['Constrained pressure','Marginal gain'],width=6.35)
    for ax,col,k,lab in [(a,BLUE,'pressure',r'$P_v(d)$'),(b,RED,'gain',r"$P_v^\prime(d)$")]:
        ax.axvspan(MU,.19,color='.94')
        ax.axvline(MU,color=INK,ls=':',lw=.85)
        ax.plot(data.density,data[k],color=col,lw=1.3)
        ax.set(xlabel='Cap density $d$',ylabel=lab,xlim=(0,.19))
        ax.set_xticks([0,.05,.10,MU,.19],['0','0.05','0.10',r'$\mu$','0.19'])
    save(fig,out,'pressure')

    from bridge import calculate
    _,table = calculate(base)
    fig,(a,b) = panels(1,2,1.81,['Lower odd space','Gap recovery'],width=6.35)
    assert len(table[table.b>0])==188
    for i,w in enumerate([12,16,22,28]):
        g = table[(table.s==1)&(table.w==w)&(table.b>0)]
        for ax,x,y in [(a,g.delta,g.separation),(b,g.separation,g.recovery)]:
            ax.plot(x,y,marker=MARK[i],color=MULTI[i],label=f'$W={w}$',
                    mfc='white' if i in (0,3) else MULTI[i],ls=['-','--','-.',':'][i])
    a.set(xlabel=r'Pressure loss $\Delta_W$',ylabel='$1-R$')
    b.set(xlabel='$1-R$',ylabel=r'$\gamma_b/\gamma$')
    a.legend(ncol=2,loc='lower right',fontsize=8,handlelength=1.3,columnspacing=.6)
    save(fig,out,'bridge')


def crossings(axes):
    for ax in axes:
        ax.axis('off')
    for k,ax in enumerate(axes[:2]):
        ax.set_aspect('equal')
        for i in range(6):
            ax.plot([0,5],[i,i],lw=.65,color='.77')
            ax.plot([i,i],[0,5],lw=.65,color='.77')
        ax.plot([2.5]*2,[-.25,5.28],'--',color=RED)
        if k:
            ax.plot([0,1,1,4,4,2,2,5],[2,2,1,1,2,2,3,3],color=BLUE,lw=2)
            ax.scatter([0,5],[2,3],color=INK,s=22,zorder=5)
            hits=[1,2,3]
        else:
            ax.plot([1,4,4,1,1],[1,1,3,3,1],color=BLUE,lw=2)
            hits=[1,3]
        ax.scatter([2.5]*len(hits),hits,c=RED,s=19,zorder=5,edgecolor='white',lw=.5)
        ax.text(2.5,-.78,f'{len(hits)} occupied bonds',ha='center')
        ax.set(xlim=(-.4,5.4),ylim=(-1,5.39))
    ax = axes[2]
    ax.set(xlim=(0,1),ylim=(0,1))
    for y,lab,value,color in [
        (.84,r'$d\to0$',r'$\gamma_{b,j}\sim D j^2/W^2$',BLUE),
        (.51,r'$d\leq\mu-\delta$',r'$\gamma_b\leq C_\delta/W^2$',INK),
        (.18,r'$d\geq\mu+\delta$',r'$\gamma_b/\gamma\to 1$',RED)]:
        ax.text(.01,y,lab,va='center',fontsize=9.4)
        ax.text(.45,y,value,va='center',color=color,fontsize=9.6)
    for y in [.345,.675]:
        ax.axhline(y,color='.7',lw=.6)


def render(base,out):
    out.mkdir(exist_ok=True,parents=True)
    with plt.rc_context(RC):
        cap_plots(base,out)
        profiles(base,out)
        spectrum(base,out)
        geometry(base,out)


if __name__=='__main__':
    render(Path('dev_artifacts/physics'),Path('paper/generated'))
