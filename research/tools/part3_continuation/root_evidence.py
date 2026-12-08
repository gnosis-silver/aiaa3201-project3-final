"""Evidence tables/figures for coordinator-owned lines; no new fitting."""
from core import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse

def get(name):return json.loads((OUT/name/'result.json').read_text(encoding='utf-8'))
def read(name,file):return list(csv.DictReader((OUT/name/file).open(encoding='utf-8')))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='root-evidence-003');ap.add_argument('--structure-run',default='structure-006');a=ap.parse_args()
    folder,meta=start(a.name,'root',dict(purpose='paired evidence and loss/protection tradeoffs from completed runs; no refit',structure_run=a.structure_run))
    try:
        sr=get(a.structure_run);st=get('stereo-003');va=get('video-003')
        rr=read(a.structure_run,'per_image.csv');index={(int(r['id']),r['variant']):r for r in rr};ids=manifest()['development_ids']
        pairs=[]
        for method,reference in [('dav2_structure','baseline'),('self_structure','baseline'),('high_structure','baseline'),
                ('dav2_structure_cal004','calibration004'),('high_structure_cal004','calibration004'),('level8_direct','baseline')]:
            for role in ['tuning64','prior96','additional635','all']:
                chosen=[i for i in ids if role=='all' or index[(i,reference)]['role']==role]
                delta=np.array([float(index[(i,method)]['AbsRel'])-float(index[(i,reference)]['AbsRel']) for i in chosen])
                ed=np.array([float(index[(i,method)]['edge_AbsRel'])-float(index[(i,reference)]['edge_AbsRel']) for i in chosen])
                groups=manifest()['group_by_id'];by={g:float(np.mean([d for i,d in zip(chosen,delta) if groups[str(i)]==g])) for g in set(groups[str(i)] for i in chosen)}
                pairs.append(dict(method=method,reference=reference,role=role,images=len(chosen),delta_AbsRel=float(delta.mean()),delta_edge_AbsRel=float(ed.mean()),
                    improved=int((delta<0).sum()),worse=int((delta>0).sum()),p05=float(np.quantile(delta,.05)),p95=float(np.quantile(delta,.95)),worst=float(delta.max()),
                    scenario_groups=len(by),scene_equal_delta=float(np.mean(list(by.values())))))
        csvout(folder/'structure_paired_changes.csv',pairs)
        ss=read('stereo-003','per_scene.csv');indexs={(r['scene'],r['variant']):r for r in ss};scenes=sorted({r['scene'] for r in ss})
        deltas=[]
        for s in scenes:
            base=float(indexs[(s,'old006_exact')]['MAE_px']);new=float(indexs[(s,'local_risk_harm0.0')]['MAE_px']);raw=float(indexs[(s,'old_mono')]['MAE_px'])
            deltas.append(dict(scene=s,family=indexs[(s,'old006_exact')]['family'],original_mono_MAE=raw,old006_MAE=base,risk_MAE=new,change_vs006=new-base,change_vs_original=new-raw))
        csvout(folder/'stereo_paired_changes.csv',deltas)
        fig,ax=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
        names=['baseline','dav2_structure','self_structure','high_structure'];display=['Original','DA edges','Self edges','High-res edges']
        ax[0].bar(display,[sr['summary'][k]['all']['edge_AbsRel'] for k in names],color=['#999','#478','#aaa','#6a7']);ax[0].set_ylim(.15,.162);ax[0].set_ylabel('Edge-band AbsRel (795 development)');ax[0].tick_params(axis='x',rotation=15)
        ax[1].barh(scenes,[r['change_vs006'] for r in deltas],color=['#b65' if r['change_vs006']>0 else '#478' for r in deltas]);ax[1].axvline(0,color='k',lw=.7);ax[1].set_xlabel('MAE change vs stereo006 (px; lower better)');ax[1].set_title('Nested risk controller; 15 reused trainQ scenes')
        fig.savefig(folder/'structure_stereo_evidence.png',dpi=180);fig.savefig(folder/'structure_stereo_evidence.svg');plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        videorows=[]
        for ax,(model,table) in zip(axes,va['summary'].items()):
            for name,c in table.items():
                videorows.append(dict(model=model,variant=name,**c))
                color='#c74' if name=='bounded_edge003' else ('#777' if name.startswith('fixed') else '#578')
                ax.scatter(c['raw_edge_change'],c['independent_LK_track_L1'],c=color,s=45 if name=='bounded_edge003' else 20)
                if name in ['raw','fixed01','fixed05','bounded_edge003']:
                    offset={'raw':(7,5),'fixed01':(8,12),'fixed05':(6,-10),'bounded_edge003':(10,-24)}[name]
                    ax.annotate(name,(c['raw_edge_change'],c['independent_LK_track_L1']),xytext=offset,textcoords='offset points',
                                fontsize=8,arrowprops=dict(arrowstyle='-',lw=.5,color='#777'))
            ax.set_title(model+' native output');ax.set_xlabel('Change at original depth edges');ax.set_ylabel('Independent LK track change (lower)')
        fig.suptitle('Stability vs edge alteration; proxy evidence, no depth ground truth',fontsize=11)
        fig.savefig(folder/'video_tradeoff.png',dpi=180);fig.savefig(folder/'video_tradeoff.svg');plt.close(fig);csvout(folder/'video_tradeoff.csv',videorows)
        dump(OUT/'models/temporal_bounded.json',dict(config=dict(weight=.75,cap=.02,edge_cap=.003,edges=True),
            coordinate='clip-global fixed normalized relative inverse depth; not meters',evidence='video-003',
            limitation='Stability/response proxies only, no temporalGT or demonstrated visible raw flicker',
            max_change=.02,edge_max_change=.003,newly_visible='current frame exactly'))
        finish(folder,meta,dict(structure_pairs=pairs,stereo_changes=deltas,
            source_runs=[a.structure_run,'stereo-003','video-003'],figures=['structure_stereo_evidence.png','video_tradeoff.png'],
            structure004_superseded='global10m clamp before calibration confounded combined metrics',
            structure005_superseded='hidden20m input clamp removed; final science in structure006, boundary002 quantifies runtime changes'))
        print(json.dumps(dict(pairs=len(pairs),scenes=len(deltas))),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
