"""Figures for the primary point and the full, prespecified grid."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .run import K, ETA
from ...baselines.budgets import hull

COLORS = ['#444c5a','#0069ab','#ca5600','#008575']
MODELS = ['E0','E1','E2','E3']


def primary(df):
    return df[(df.model=='E0') | (df.eta==.1)]


def bars(ax,df,x,y,label):
    z = df.pivot(index=x,columns='model',values=y)[MODELS]
    z.plot.bar(ax=ax,color=COLORS,rot=0,width=.8,legend=False)
    ax.set_ylabel(label)
    ax.grid(axis='y',alpha=.2)


def main(out):
    def load(name):
        return pd.read_csv(out/f'{name}.csv')
    def save(fig,name):
        fig.savefig(out/f'{name}.png',dpi=155,bbox_inches='tight')
        plt.close(fig)
    weights = load('weights').query("fold=='pool'")
    df = load('metrics').query("dataset=='all'").merge(weights[['model','eta','ess']])
    fields = dict(macro='Macro-F1 (8 classes)',rho='Spearman (score)',exact='Exact k accuracy',
                  zero='Predicted k = 0',recall='D recall',auc='D AUROC',acc='String Acc',
                  input='Mean input tokens',fixed_gap='String Acc − fixed hull',ess='Training pool ESS')
    fig,axes = plt.subplots(5,2,figsize=(12,16),layout='constrained')
    for ax,(key,title) in zip(axes.flat,fields.items()):
        ax.axhline(df[df.model=='E0'][key].iloc[0],color=COLORS[0],ls='--',label='E0')
        ax.axvline(.1,color='#9988aa',lw=1)
        for m,color,marker in zip(MODELS[1:],COLORS[1:],'o^s'):
            z = df[df.model==m].sort_values('eta')
            ax.plot(z.eta,z[key],marker=marker,ms=4,color=color,label=m)
        ax.set_xticks(ETA,[f'{e:g}' for e in ETA],rotation=45)
        ax.set_title(title)
        ax.grid(alpha=.2)
        ax.set_xlabel('η')
    axes[0,0].legend(ncol=2,fontsize=9)
    fig.suptitle('Retrieval sensitivity weighting  |  primary η = 0.1',fontsize=16)
    save(fig,'eta')
    fig,axes = plt.subplots(1,2,figsize=(12,4),layout='constrained')
    d = load('distribution').query("field=='s' and dataset=='all' and pool!='original'")
    d.pivot(index='value',columns='pool',values='share').plot.bar(ax=axes[0],rot=0)
    axes[0].set(xlabel='Sensitivity S',ylabel='Question share')
    shares = primary(weights).set_index('model')[[f'share{k}' for k in K]].T
    shares.index = K
    shares.plot.bar(ax=axes[1],color=COLORS,rot=0)
    axes[1].set(xlabel='Robust training label k',ylabel='Weight share (η = 0.1)')
    save(fig,'distribution')
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,(key,title) in zip(axes.T,[('B','B perturbations'),('original','Original order')]):
        t = primary(load('types'))
        bars(ax[0],t[t.definition==key],'kind','acc','String Acc')
        bars(ax[1],t[t.definition==key],'kind','input','Mean input tokens')
        ax[0].set(title=title,xlabel='')
        ax[0].legend()
        ax[1].set_xlabel('Question type')
    save(fig,'types')
    fig,axes = plt.subplots(2,2,figsize=(10,9),layout='constrained')
    for ax,(m,g) in zip(axes.flat,primary(load('confusion')).groupby('model')):
        a = g[[f'pred{k}' for k in K]].values
        ax.imshow(np.log1p(a),cmap='Blues',vmin=0,vmax=np.log1p(743))
        for (i,j),n in np.ndenumerate(a):
            ax.text(j,i,str(n),ha='center',va='center',color='white' if n>45 else 'black')
        ax.set_xticks(range(8),K)
        ax.set_yticks(range(8),K)
        ax.set(title=m if m=='E0' else m+'  η = 0.1',xlabel='Predicted k',ylabel='B label k')
    save(fig,'confusion')
    fig,axes = plt.subplots(1,2,figsize=(13,5),layout='constrained')
    hist = load('references').query("dataset=='all'")
    fixed = hist[hist.model.str.startswith('k')].sort_values('input').reset_index(drop=True)
    path = fixed.iloc[hull(fixed.input.values,fixed.acc.values)]
    for ax in axes:
        ax.plot(path.input,path.acc,'--',color='#80858e',label='Fixed hull')
        ax.scatter(fixed.input,fixed.acc,color='#80858e',marker='x')
        for r in fixed.itertuples():
            ax.annotate(r.model,(r.input,r.acc),xytext=(1,5),textcoords='offset points')
        for m,color in zip(MODELS,COLORS):
            z = df[df.model==m].sort_values('eta')
            ax.plot(z.input,z.acc,'o-',color=color,label=m,ms=4)
            z = primary(z)
            ax.scatter(z.input,z.acc,marker='*',s=160,color=color,edgecolor='black',lw=.5,zorder=4)
        ax.set(xlabel='Mean input tokens',ylabel='String Acc')
        ax.grid(alpha=.2)
    axes[0].set_xscale('log')
    axes[0].legend()
    axes[0].margins(y=.13)
    axes[1].set(xlim=(df.input.min()-30,df.input.max()+30),
                ylim=(df.acc.min()-.005,max(df.acc.max(),df.hull.max())+.005))
    fig.suptitle('Original order  |  stars mark E0 and η = 0.1  |  right: router range')
    save(fig,'cost')


if __name__=='__main__':
    main(Path(sys.argv[1]))
