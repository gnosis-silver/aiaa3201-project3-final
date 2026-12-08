"""Make a research figure for the real aperture and real-view evidence."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from assets import PROJECT, sha, write_json
from ebb import OUT
from verify import load, table
from research_round21_20261120.optics import srgb


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'text.color':'#172b3a',
                         'axes.labelcolor':'#172b3a', 'axes.titlecolor':'#172b3a', 'axes.titleweight':'bold',
                         'axes.spines.top':False, 'axes.spines.right':False, 'axes.spines.left':False,
                         'axes.spines.bottom':False, 'figure.facecolor':'#fafbfc', 'axes.axisbelow':True})


def photo(axis, image, title):
    axis.imshow(np.clip(srgb(image), 0., 1.), interpolation='nearest')
    axis.set_title(title, fontsize=9.5, loc='left')
    axis.set_axis_off()


def draw_ebb(folder, qa):
    fig = plt.figure(figsize=(10.5, 6.8), layout='constrained')
    top, chart = fig.subfigures(2,1,height_ratios=(1.33,1.), hspace=.045)
    top.suptitle('Canon aperture bracket, EBB validation scene 128', x=.03, ha='left', fontsize=12, fontweight='bold')
    with np.load(folder/'128.npz', allow_pickle=False) as frames:
        axes = top.subplots(1,4)
        h,w = frames['input'].shape[:2]
        crop = np.s_[h//6:5*h//6,w//5:4*w//5]
        for ax, (key,title) in zip(axes, (('input','f/16 input'),('single_disk','Depth-selected disk'),
                                        ('soft_layers','Two-layer rendering'),('reference','Captured f/1.8'))):
            photo(ax, frames[key][crop], title)
    chart.suptitle('Captured-reference error across 50 photo pairs', x=.03, ha='left', fontsize=12, fontweight='bold')
    a,b=chart.subplots(1,2)
    labels = ('f/16 input','Depth disk','Project Gaussian','Soft layers')
    keys = ('sharp','single_disk','protected_gaussian','soft_layers')
    for ax, name, title in ((a,'edges','Predicted depth edges'),(b,'valid','Held-out tiles')):
        values = qa['ebb']['all'][name]['mean_mae_pp']
        y = [values[k] for k in keys]
        bars = ax.bar(range(4),y,color=['#8797a0','#25628d','#4d7980','#aa5b38'],width=.62)
        ax.bar_label(bars,fmt='%.2f',fontsize=9,padding=4)
        ax.set_xticks(range(4),labels,fontsize=8)
        ax.set_title(title,loc='left',fontsize=11)
        ax.set_ylabel('Linear RGB MAE (pp)')
        ax.set_ylim(0,max(y)*1.22)
        ax.tick_params(length=0)
        ax.grid(axis='y',color='#d7e0e6',linewidth=.7)
    return fig


def draw_light(folder, mono):
    fig = plt.figure(figsize=(11.5,7.65), layout='constrained')
    inputs, render, stats = fig.subfigures(3,1,height_ratios=(.93,.94,1.15),hspace=.035)
    inputs.suptitle('Stanford CDs: independent observations of the hidden background', x=.025, ha='left', fontsize=12,fontweight='bold')
    render.suptitle('Foreground-focused computational aperture', x=.025, ha='left', fontsize=12,fontweight='bold')
    with np.load(folder/'cds.npz',allow_pickle=False) as data, np.load(mono/'cds-mono.npz',allow_pickle=False) as model:
        for ax,(key,title) in zip(inputs.subplots(1,4), (('input','Center RGB'),('side_observed','Side RGB, view 50'),
                                                        ('side_warped','Side mapped to poster'),('cleared','After removing plants'))):
            photo(ax,data[key],title)
        prefix='plants__foreground__'
        for ax,(im,title) in zip(render.subplots(1,4),((model[prefix+'center_layers__52'],'Center layers'),
                             (model[prefix+'side__50'],'Add view 50'),(model[prefix+'side__54'],'Add view 54'),
                             (data[prefix+'reference'],'34 held-out camera views'))):
            photo(ax,im,title)
    a,b=stats.subplots(1,2)
    by_view = {int(r['side_id']):r for r in table(folder/'visibility.csv')}
    for ids, direction, color in (((50,49,48), '+u', '#aa5b38'), ((54,55,56), '−u', '#25628d')):
        a.plot((60,90,120), [100*float(by_view[i]['visible_fraction']) for i in ids], '-o',
               color=color, label=f'{direction} from center',markersize=4)
    a.set_title('Recovered area depends on side',loc='left',fontsize=10.5)
    a.set_ylabel('Visible fraction of hidden area (%)')
    a.set_xlabel('Horizontal baseline (archive units)')
    a.set_xticks((60,90,120))
    a.legend(frameon=False,fontsize=8)
    selected = [r for r in table(mono/'scores.csv') if r['case']=='plants' and r['reference']=='reference']
    idx={(r['focus'],r['region'],r['method'],int(r['side_id'])):float(r['mae_pct']) for r in selected}
    keys = (('center_layers',52),('withheld',50),('side',50),('withheld',54),('side',54))
    names = ('Center','50 masked','50 full','54 masked','54 full')
    for j, (focus, region, name, color) in enumerate((('foreground','near_background','Near background, foreground focus','#25628d'),
                                                       ('background','mixed_edge_proxy','Edge, background focus','#aa5b38'))):
        x=np.arange(5) + (-.18 if j==0 else .18)
        b.bar(x,[idx[focus,region,k,i] for k,i in keys],width=.34,label=name,color=color)
    b.set_xticks(range(5),names,fontsize=8)
    b.set_title('Fixed monocular coverage',loc='left',fontsize=10.5)
    b.set_ylabel('Linear RGB MAE (pp)')
    b.set_ylim(0,8.1)
    b.legend(frameon=False,fontsize=7.5,loc='upper right')
    for ax in (a,b):
        ax.grid(axis='y',color='#d7e0e6',linewidth=.7)
        ax.tick_params(length=0)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',required=True,type=int)
    args=parser.parse_args()
    index=f'{args.attempt:03}'
    qa=OUT/f'DELIVERY_QA-{index}.json'
    style()
    figures = ((draw_ebb(OUT/f'ebb-{index}',load(qa)), 'captured-aperture-pairs'),
               (draw_light(OUT/f'light-field-{index}',OUT/f'mono-{index}'), 'captured-side-views'))
    paths=[]
    for fig,name in figures:
        path=OUT/f'{name}-{index}.png'
        paths.append(path)
        fig.savefig(path,dpi=160)
        plt.close(fig)
    write_json(OUT/f'figures-{index}.json', dict(inputs={p.relative_to(PROJECT).as_posix():sha(p) for p in (qa,Path(__file__))},
               outputs={p.relative_to(PROJECT).as_posix():sha(p) for p in paths}))


if __name__ == '__main__':
    main()
