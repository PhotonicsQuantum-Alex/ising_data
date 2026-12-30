"""Rate shifts from the recorded spectra. Negative rates are deliberately retained."""
import numpy as np
import pandas as pd
import json
from response_tables import base, gen, table, plt, out, load

src = base/'decay1'
def shift(v):
    if abs(v)>=1.e-4:
        return f'{v:.5f}'
    m,e=f'{v:.2e}'.split('e')
    return f'${m}'+r'\!\times\!10^{'+str(int(e))+'}$'


def render():
    a = pd.DataFrame(map(json.loads,(src/'strip.jsonl').read_text().splitlines()))
    assert len(a)==40
    rows = []
    rates = []
    from matplotlib.lines import Line2D
    fig,axes = plt.subplots(1,3,figsize=(7.2,2.68),width_ratios=[1,1,1.15])
    blue,red,green = '#215d93','#ba431f','#15775f'
    cfg = json.loads((base/'strip_design.json').read_text())
    for (shape,beta),g in a.groupby(['shape','beta']):
        assert g.b.tolist()==list(range(5))
        x = np.array(g.logtau.tolist())
        bias = x-x[-1]
        limits = np.argmax(abs(np.expm1(bias))<=.05,axis=0)
        label = '$P_8$' if shape=='8x1' else '$3^2$'
        rows.append([label,beta,f'{g.rate.iloc[-1]:.5f}',*[shift(v) for v in (g.rate-g.rate.iloc[-1])[:2]],*limits])
        for i,r in enumerate(g.itertuples()):
            for j,M in enumerate(cfg['separations']):
                rates.append(dict(shape=shape,beta=beta,b=i,M=M,gamma=r.rate,shift=r.rate-g.rate.iloc[-1],
                                  coeff=r.c1-r.c0,logtau=x[i,j],logbias=bias[i,j],minimum=limits[j]))
        if beta==.24:
            ax=axes[int(shape=='3x3')]
            xx = np.array(cfg['separations'])
            for k,(color,mark) in enumerate([(blue,'o'),(red,'s'),(green,'^')]):
                ax.plot(xx,bias[k],color=color,marker=mark,ms=4,label=f'$b={k}$',
                        lw=1.25,clip_on=False)
            title = r'(a) Path $P_8$' if shape=='8x1' else r'(b) Square $3\times3$'
            ax.set_title(title,fontsize=9)
            ax.set_xlabel(r'Separation $M$',fontsize=8)
            ax.axhline(0,c='.48',lw=.75,ls=':',zorder=0)
            ax.set_xscale('log',base=2)
            ax.set_xticks(xx,xx)
            ax.margins(x=.065,y=.09)
    axes[0].set_ylabel(r'Log ratio $\log(\tau_b/\tau)$',fontsize=8)
    axes[0].legend(frameon=False,fontsize=7.5,loc='upper left',handlelength=1.55,
                   borderaxespad=.45,handletextpad=.5)
    df=pd.DataFrame(rates)
    df.to_csv(out/'decay.csv',index=False)
    ax=axes[2]
    shape_keys=[]
    for shape,color,mark,label in [('8x1','#67489c','o',r'$P_8$'),
                                   ('3x3','#b25b00','s',r'$3\times3$')]:
        d=df[(df['shape']==shape)&(df.b==1)&(df.M==8)].sort_values('beta')
        shifts=d['shift'].to_numpy()
        beta=d.beta.to_numpy()
        # A sign reversal passes through zero, which has no point on a log axis.
        for j in range(1,len(beta)):
            if shifts[j-1]*shifts[j]>0:
                pair=slice(j-1,j+1)
                ax.plot(beta[pair],abs(shifts[pair]),color=color,lw=1.2)
        for x,y in zip(beta,shifts):
            ax.plot(x,abs(y),marker=mark,ms=5,mec=color,mew=1.25,
                    mfc=color if y>0 else 'white',ls='none',zorder=3)
        shape_keys.append(Line2D([],[],color=color,marker=mark,ms=4,
                                 mfc='white',label=label,lw=1.2))
    ax.set_yscale('log')
    ax.minorticks_off()
    ax.set_ylim(4e-8,1)
    ax.set_yticks([10.**i for i in range(-7,1)])
    ax.set_xlabel(r'Inverse temperature $\beta$',fontsize=8)
    ax.set_ylabel(r'$|\gamma_1-\gamma|$',fontsize=9,labelpad=1)
    ax.set_title(r'(c) Shift at $b=1$',fontsize=9)
    ax.set_xticks(beta,[f'{x:.2f}' for x in beta])
    ax.margins(x=.095)
    ax.add_artist(ax.legend(handles=shape_keys,frameon=False,fontsize=7,
                            loc='upper left',handletextpad=.5,handlelength=1.65))
    sign_keys=[Line2D([],[],color='.18',marker='o',ms=4,mfc=c,ls='none',label=l)
               for c,l in [('.18','Positive'),('white','Negative')]]
    ax.legend(handles=sign_keys,frameon=False,fontsize=7,loc='lower right',
              handletextpad=.4,handlelength=.8)
    for ax in axes:
        ax.grid(axis='y',color='.90',lw=.45)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7,length=2.8,pad=2)
        ax.spines[['top','right']].set_visible(False)
    fig.tight_layout(pad=.45,w_pad=.65)
    fig.savefig(gen/'decay.pdf',metadata={'CreationDate':None})
    table('rates',rows)
    d = pd.concat([load('current_grid1',768),load('slab_test1',256)])
    checks=pd.DataFrame(map(json.loads,(src/'precision.jsonl').read_text().splitlines()))
    assert len(checks)==34 and checks.relative.max()<3e-16
    d['flip']=d.truth*d.cut1<0
    d['outside']=d.cut1.abs()>1
    safety=d.groupby(['ensemble','size','beta']).agg({'cut1_den':'min','flip':'sum','outside':'sum','truth':'size'})
    safety.to_csv(out/'stability.csv')
    print(safety.groupby(level=0)[['flip','outside','truth']].sum())

if __name__=='__main__':
    render()
