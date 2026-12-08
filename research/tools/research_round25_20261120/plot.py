"""Plot the same-area trade-offs and the attribution in the photographed scene."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run import OUT, PROJECT, load, sha, write_json
from research_round25_20261120.verify import rows
from research_round21_20261120.optics import srgb

INK='#14293a'
BLUE='#28638c'
RUST='#b1563a'
GREEN='#368076'
GRAY='#97a2aa'
GRID='#d2dde3'


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,
                         'axes.titlecolor':INK,'axes.titleweight':'bold','axes.axisbelow':True,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                         'figure.facecolor':'#fafbfc'})


def line_data(data,kind,noise,focus,region,pair):
    groups=defaultdict(list)
    for r in data:
        if (r['kind'],r['noise'],r['focus'],r['region'],r['pair'],r['reference'],r['controls'])==(kind,noise,focus,region,pair,'full','delta'):
            groups[r['method'],float(r['area'])].append(r)
    return {key:(100*mean(float(r['damage']) for r in group),mean(float(r['gain_pp']) for r in group)) for key,group in groups.items()}


def tradeoff(data):
    fig=plt.figure(figsize=(11.8,3.85),layout='constrained')
    layout=fig.add_gridspec(2,3,height_ratios=(1.,.10))
    axes=[fig.add_subplot(layout[0,i]) for i in range(3)]
    items=(('real','mono','foreground','near_background','50-54','Plants in focus\nAdjacent background'),
           ('real','mono','background','mixed','50-54','Background in focus\nMixed-edge proxy'),
           ('real_printed','mono','foreground','valid','50-54','Printed poster control\nWhole evaluated area'))
    methods=(('random','Random',GRAY,'x'),('magnitude','Edit magnitude',RUST,'s'),('visibility','Visibility',BLUE,'o'),
             ('perturbation','Visibility + reliability + stability',GREEN,'D'))
    for ax,item in zip(axes,items):
        values=line_data(data,*item[:5])
        for method,label,color,marker in methods:
            x,y=np.asarray([values[method,a] for a in (.15,.35,.7,1.)]).T
            ax.plot(x,y,color=color,alpha=.76,lw=1.35)
            ax.scatter(x[1],y[1],c=color,marker=marker,s=52,label=label,zorder=4)
        ax.axhline(0,color=GRID,lw=1.1)
        ax.set_title(item[-1],loc='left',fontsize=10.5)
        ax.set_xlabel('Pixels with larger error (%)')
        ax.set_ylabel('Mean MAE reduction (pp)')
        ax.grid(axis='y',color=GRID,linewidth=.75)
    labels=fig.add_subplot(layout[1,:])
    labels.axis('off')
    handles,names=axes[0].get_legend_handles_labels()
    labels.legend(handles,names,loc='center',frameon=False,ncol=4,fontsize=8)
    fig.suptitle('Same write area for all rules at each point. Markers show the 35% budget.',
                 x=.028,ha='left',weight='bold',fontsize=11)
    return fig


def image(ax,img,label):
    ax.imshow(np.clip(srgb(img),0.,1.),interpolation='nearest')
    ax.set_title(label,loc='left',fontsize=9.5)
    ax.set_axis_off()


def attribution(out, n, main, data):
    f=plt.figure(figsize=(11.8,6.6),layout='constrained')
    a,b=f.subfigures(2,1,height_ratios=(1.,1.2),hspace=.06)
    a.suptitle('Stanford CDs, plants in focus, side 54',x=.028,ha='left',fontsize=12,weight='bold')
    with np.load(out/f'attribution-{n}.npz',allow_pickle=False) as d, np.load(main/'plants-mono.npz',allow_pickle=False) as ref:
        table=[('Continuous-depth kernel',d['foreground__continuous']),('Same-mask center layers',d['foreground__center_patch']),
               ('Same mask + real side color',d['foreground__side_patch']),('34 held-out camera views',ref['foreground__ref'])]
        for ax,(label,frame) in zip(a.subplots(1,4),table):
            image(ax,frame,label)
    variations=('continuous','side_delta','center_patch','withheld_patch','side_patch')
    labels=('Continuous\ndepth','Side\ndelta','Center\nlayers','Side layers\nnew color masked','Side layers\nfull color')
    colors=(GRAY,RUST,BLUE,'#6394a2',GREEN)
    for ax,focus,region,title,ylim in zip(b.subplots(1,2),('foreground','background'),('near_background','mixed'),
            ('Plants in focus · adjacent background','Background in focus · mixed-edge proxy'),((8.,10.25),(10.23,10.43))):
        pick=[r for r in data if (r['kind'],r['focus'],r['region'],r['pair'],r['reference'])==('real',focus,region,'50-54','full')]
        vals=[mean(float(r['mae_pp']) for r in pick if r['variant']==v) for v in variations]
        ax.scatter(range(5),vals,c=colors,s=46,zorder=4)
        for i,val in enumerate(vals):
            ax.annotate(f'{val:.2f}',(i,val),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
        ax.set_ylim(*ylim)
        ax.set_xticks(range(5),labels,fontsize=8)
        ax.set_title(title,loc='left',fontsize=11)
        ax.set_ylabel('Linear RGB MAE (pp)')
        ax.grid(axis='y',color=GRID,linewidth=.75)
    return f


def direction(data):
    f,axes=plt.subplots(1,2,figsize=(9.7,3.4),layout='constrained')
    policies=('first','second','oracle_visibility','center_geometry','two_previews')
    labels=('Fixed +','Fixed −','Most hidden\narea','Center\ngeometry','Two preview\nimages')
    pick=[r for r in data if (r['kind'],r['noise'],r['focus'],r['pair'])==('asymmetric','stress','foreground','nominal')]
    for ax,key,title,scale,ytext in ((axes[0],'true_aperture','Actually useful background rays',100.,'Share of needed rays (%)'),
                                     (axes[1],'error_regret','Error after choosing a direction',1.,'MAE above best side (pp)')):
        vals=[scale*mean(float(r[key]) for r in pick if r['policy']==p) for p in policies]
        bars=ax.bar(range(len(vals)),vals,color=(GRAY,GRAY,RUST,BLUE,GREEN),width=.59)
        ax.bar_label(bars,fmt='%.1f' if scale==100 else '%.3f',padding=3,fontsize=9)
        ax.set_ylim(0,max(vals)*1.23)
        ax.set_xticks(range(len(vals)),labels,fontsize=8)
        ax.set_title(title,loc='left',fontsize=11)
        ax.set_ylabel(ytext)
        ax.grid(axis='y',color=GRID,linewidth=.7)
    f.suptitle('12 synthetic asymmetric layouts, stress depth, foreground focus',x=.045,ha='left',fontsize=11,weight='bold')
    return f


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=int,required=True)
    args=parser.parse_args()
    n=f'{args.attempt:03}'
    main=OUT/f'local-{n}'
    qa=OUT/f'DELIVERY_QA-{n}.json'
    assert load(qa)['status']=='passed'
    style()
    figures=((tradeoff(rows(main/'scores.csv')),'same-area-tradeoffs'),
             (attribution(OUT,n,main,rows(OUT/f'attribution-{n}.csv')),'patch-attribution'),
             (direction(rows(main/'view_choice.csv')),'aperture-aware-direction'))
    paths=[]
    for fig,label in figures:
        path=OUT/f'{label}-{n}.png'
        fig.savefig(path,dpi=165)
        plt.close(fig)
        paths.append(path)
    write_json(OUT/f'figures-{n}.json',dict(inputs={p.relative_to(PROJECT).as_posix():sha(p) for p in (qa,Path(__file__))},
               outputs={p.relative_to(PROJECT).as_posix():sha(p) for p in paths}))


if __name__=='__main__':
    main()
