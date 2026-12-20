"""Draw observed size points, connecting segments and seed standard deviations."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
from .check import OUT

COLORS={'L1':'#1A649B','L6':'#AD4422','zero':'#59605F'}
NAMES={'nq':'NQ','triviaqa':'TriviaQA','musique':'MuSiQue','frames':'FRAMES-dev','hotpotqa':'HotpotQA'}


def panel(ax,data,metric,title,variant='main',subset='all',paired=False,baseline=False):
    frame=data[(data.variant==variant)&(data.subset==subset)]
    for m in (['L1','L6','zero'] if baseline else ['L1','L6']):
        for part in (['train','validation'] if paired else ['validation']):
            train=part=='train'
            f=frame[(frame.method==m)&(frame.split==part)&(frame.fold==('mean' if train else 'pooled'))]
            x=f.n.to_numpy()
            y=f[metric+'_mean'].to_numpy()
            sd=f[metric+'_std'].to_numpy()
            label='Always k = 0' if m=='zero' else m+(' train' if train else ' validation')
            color=COLORS[m]
            ax.plot(x,y,marker={'zero':None,'L1':'o','L6':'s'}[m],ms=4,
                    ls=':' if m=='zero' else '--' if train else '-',lw=1.6,color=color,
                    mfc='white' if train else color,label=label)
            ax.fill_between(x,y-sd,y+sd,color=color,alpha=.12,lw=0)
    if metric=='rho':
        ax.axhline(0,c='#80848a',lw=.7,zorder=0)
    ax.set_title(title,loc='left',weight='bold',fontsize=11)
    ax.set_xlabel('Training questions per fold')
    ax.set_ylabel({'rho':'Spearman ρ','loss':'Mean loss per question','exact':'Exact k accuracy',
                   'macro_f1':'Macro-F1'}[metric])
    ax.grid(axis='y',color='#d6dbe0',alpha=.7,lw=.6)
    ax.spines[['top','right']].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))


def main():
    data=pd.read_csv(OUT/'summary.csv')
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    def save(i,panels,cols=1):
        fig,axes=plt.subplots((len(panels)+cols-1)//cols,cols,figsize=(5.6 if cols==1 else 9,
                            3.8 if len(panels)<=2 else 8.4),squeeze=False)
        for ax,(metric,title,kwargs) in zip(axes.flat,panels):
            panel(ax,data,metric,title,**kwargs)
        fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
        fig.text(.5,.015,'Bands show ±1 SD across five sampling seeds, not confidence intervals.',
                 ha='center',fontsize=8,color='#404950')
        fig.tight_layout(rect=(0,.045,1,.91 if len(panels)<=2 else .96),h_pad=2,w_pad=2)
        for ext in ['png','pdf']:
            fig.savefig(OUT/f'figure{i}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    save(1,[('rho','Pooled out-of-fold ranking',{})])
    save(2,[('rho','Training fit (A) and out-of-fold ranking (B)',dict(paired=True))])
    save(3,[('loss','Ordinal loss with method-specific supervision',dict(paired=True))])
    save(4,[(k,t,dict(baseline=True)) for k,t in [('exact','Budget classification'),('macro_f1','Class balance')]],2)
    save(5,[('rho',t,dict(subset=k)) for k,t in list(NAMES.items())+[('expandable','Four expandable datasets')]],2)
    save(6,[('rho','Balanced four-dataset training and validation',dict(variant='four'))])
    save(7,[('rho','Fixed relative regularization',dict(variant='scaled'))])


if __name__=='__main__':
    main()
