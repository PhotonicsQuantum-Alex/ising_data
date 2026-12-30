"""Schematic of local crossings and the two limiting shapes. No measured data."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
blue='#174677';orange='#ba4a19';teal='#087d72';gray='#acbaca'
fig,axs=plt.subplots(1,3,figsize=(7.25,2.55))
for ax in axs:
    ax.axis('off')
for k,ax in enumerate(axs[:2]):
    for i in range(6):ax.plot([0,5],[i,i],lw=.7,color=gray,zorder=0)
    for i in range(6):ax.plot([i,i],[0,5],lw=.7,color=gray,zorder=0)
    ax.plot([2.5]*2,[-.32,5.37],'--',color=orange,lw=1.2)
    ax.scatter(*np.meshgrid(range(6),range(6)),s=5,color=gray)
    if k==1:
        x,y=zip(*[(0,2),(1,2),(1,1),(4,1),(4,2),(2,2),(2,3),(5,3)])
        ax.plot(x,y,c=blue,lw=2.6)
        ax.scatter([0,5],[2,3],c=blue,s=22,zorder=5)
        hits=[1,2,3]
    else:
        ax.plot([1,4,4,1,1],[1,1,3,3,1],c=blue,lw=2.6)
        hits=[1,3]
    ax.scatter([2.5]*len(hits),hits,c=orange,s=19,zorder=5,edgecolor='white',lw=.5)
    ax.set_xlim(-.4,5.4);ax.set_ylim(-1.25,6.4)
    ax.text(2.5,5.85,['(a) Even sector','(b) Odd sector'][k],fontsize=10,ha='center',weight='bold',color=blue)
    ax.text(2.5,-.85,['2 occupied bonds','3 occupied bonds'][k],ha='center',fontsize=9,color=orange)
ax=axs[2]
ax.set_xlim(-.05,1.1);ax.set_ylim(-.2,1.15)
x=np.linspace(0,1,300)
ax.text(.5,1.05,'(c) End-spin profile',ha='center',weight='bold',color=blue,fontsize=10)
ax.plot(x,.355*np.sqrt(np.sin(np.pi*x).clip(min=0)),lw=1.8,c=teal)
ax.plot(x,.91*np.exp(-90*(x-.5)**2),lw=1.8,c=orange)
ax.text(.02,.8,'Fixed $b$',color=orange,fontsize=9)
ax.text(.04,.48,'Full',color=teal,fontsize=9)
ax.annotate('',(.61,.62),(.39,.62),arrowprops=dict(arrowstyle='<->',lw=.8))
ax.text(.68,.59,r'$\sqrt{W}$',fontsize=9)
ax.annotate('',(1,-.042),(0,-.042),arrowprops=dict(arrowstyle='<->',lw=.8))
ax.text(.5,-.16,'Width $W$',ha='center',fontsize=9)
fig.tight_layout(pad=.15,w_pad=.6)
fig.savefig(Path(__file__).resolve().parents[2]/'paper/generated/crossings.pdf',metadata={'CreationDate':None})
