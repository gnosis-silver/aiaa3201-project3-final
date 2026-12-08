"""Paired, scene-aware descriptive evidence from saved continuation metrics."""
from __future__ import annotations
from core import *
import argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--final');ap.add_argument('--name',required=True);a=ap.parse_args()
    if a.final is None:a.final=a.source
    folder,meta=start(a.name,'calibration',dict(source=a.source,final=a.final,analysis='paired images and scene fields; descriptive, not an independent significance claim'))
    try:
        source=OUT/a.source;final=OUT/a.final;rs=json.loads((final/'result.json').read_text(encoding='utf-8'));m=manifest()
        records={name:list(csv.DictReader((source/(name+'.csv')).open(encoding='utf-8'))) for name in rs['summaries'] if name!='nested_selected'}
        if 'nested_selected' in rs['summaries']:
            records['nested_selected']=list(csv.DictReader((final/'nested_selected.csv').open(encoding='utf-8')))
        expected_ids=m['development_ids']
        for rr in records.values():
            assert [int(row['id']) for row in rr]==expected_ids and 451 in expected_ids
        paired=[];scene=[];fold_rows=[];image_rows=[]
        for name,rr in records.items():
            references=['baseline','004']
            if name.endswith('_adaptive'):references+=[name.replace('_adaptive','_common')]
            for ref in references:
                dd=np.array([float(v['AbsRel'])-float(w['AbsRel']) for v,w in zip(rr,records[ref])]);groups={}
                for row,d in zip(rr,dd):groups.setdefault(m['group_by_id'][row['id']],[]).append(float(d))
                gs=np.array([np.mean(v) for v in groups.values()]);paired.append(dict(method=name,reference=ref,images=len(dd),mean_change=float(dd.mean()),p95_change=float(np.quantile(dd,.95)),
                    worst_change=float(dd.max()),improved_images=int((dd<0).sum()),worsened_images=int((dd>0).sum()),scene_fields=len(gs),scene_equal_mean_change=float(gs.mean()),improved_scene_fields=int((gs<0).sum()),
                    same_image_near_better_far_worse=int(sum(bool(v['near_AbsRel'] and v['far_AbsRel'] and w['near_AbsRel'] and w['far_AbsRel']) and float(v['near_AbsRel'])<float(w['near_AbsRel']) and float(v['far_AbsRel'])>float(w['far_AbsRel']) for v,w in zip(rr,records[ref])))))
                scene += [dict(method=name,reference=ref,scene=g,images=len(v),mean_change=float(np.mean(v))) for g,v in groups.items()]
                for row,reference,d in zip(rr,records[ref],dd):
                    image_rows.append(dict(method=name,reference=ref,id=int(row['id']),fold=int(row['fold']),scene=m['group_by_id'][row['id']],
                        AbsRel=float(row['AbsRel']),reference_AbsRel=float(reference['AbsRel']),change=float(d),
                        near_change=float(row['near_AbsRel'])-float(reference['near_AbsRel']) if row['near_AbsRel'] and reference['near_AbsRel'] else None,
                        far_change=float(row['far_AbsRel'])-float(reference['far_AbsRel']) if row['far_AbsRel'] and reference['far_AbsRel'] else None))
                for fold in range(5):
                    mask=np.array([int(v['fold'])==fold for v in rr]);part=dd[mask]
                    record=dict(method=name,reference=ref,fold=fold,images=int(mask.sum()),mean_change=float(part.mean()),
                        p95_change=float(np.quantile(part,.95)),worst_change=float(part.max()),improved_images=int((part<0).sum()))
                    for metric in ['AbsRel','RMSE','near_AbsRel','far_AbsRel']:
                        vals=[float(v[metric])-float(w[metric]) for v,w,use in zip(rr,records[ref],mask) if use and v[metric] and w[metric]]
                        record[metric+'_change']=float(np.mean(vals)) if vals else None
                    fold_rows.append(record)
        csvout(folder/'paired_comparisons.csv',paired);csvout(folder/'scene_changes.csv',scene)
        csvout(folder/'fold_changes.csv',fold_rows);csvout(folder/'image_changes.csv',image_rows)
        coefficient_rows=list(csv.DictReader((source/'image_coefficients.csv').open(encoding='utf-8')));coefficient_summary=[]
        for method in sorted({v['method'] for v in coefficient_rows}):
            for fold in ['all',0,1,2,3,4]:
                values=np.asarray([json.loads(v['coefficients']) for v in coefficient_rows if v['method']==method and (fold=='all' or int(v['fold'])==fold)])
                for j in range(values.shape[1]):
                    lo,hi=(0.,1.) if method.startswith('strength') else (-.12,.12)
                    c=values[:,j];coefficient_summary.append(dict(method=method,fold=fold,coefficient=j,images=len(c),minimum=float(c.min()),
                        p10=float(np.quantile(c,.1)),median=float(np.median(c)),p90=float(np.quantile(c,.9)),maximum=float(c.max()),
                        fraction_within_one_percent_of_bound=float(np.mean((c<lo+.01*(hi-lo))|(c>hi-.01*(hi-lo))))))
        csvout(folder/'coefficient_summary.csv',coefficient_summary)
        if (source/'fit_progress.json').exists():
            fitlogs=json.loads((source/'fit_progress.json').read_text(encoding='utf-8'))
            result=json.loads((source/'result.json').read_text(encoding='utf-8'));optimization=[]
            for candidate,cfg in enumerate(result['configs']):
                subset=[v for v in fitlogs if v['candidate']==candidate];iterations=np.array([v['iterations'] for v in subset])
                optimization.append(dict(candidate=candidate,**cfg,fits=len(subset),successful=sum(v['success'] for v in subset),
                    median_iterations=float(np.median(iterations)),maximum_iterations=int(iterations.max()),
                    mean_objective_reduction=float(np.mean([v['initial_objective']-v['objective'] for v in subset]))))
            csvout(folder/'optimization_summary.csv',optimization)
            parameters=json.loads((source/'parameters.json').read_text(encoding='utf-8'));selected=[]
            for outer,methods in [*parameters['outer'].items(),('all',parameters['deployment'])]:
                for method,value in methods.items():
                    selected.append(dict(value['selected'],outer=outer,method=method,optimizer_success=value['fit']['success'],iterations=value['fit']['iterations']))
            csvout(folder/'selected_hyperparameters.csv',selected)
        summary_fields=['AbsRel','RMSE','near_AbsRel','middle_AbsRel','far_AbsRel','p95_change','worst_change','mean_harm_excess02','selection_objective']
        table=[dict(method=k,**{v:s.get(v) for v in summary_fields}) for k,s in rs['summaries'].items()];csvout(folder/'method_summary.csv',table)
        lines=['# 校正继续开发：实测证据与界限','',f'来源：{a.source}；完整内层选择：{a.final}。全部为反复使用的795张development，不是654 test。','',
               '|方法|AbsRel|RMSE|近段|远段|逐图变化P95|伤害目标|','|---|---:|---:|---:|---:|---:|---:|']
        for row in table:lines.append('|'+row['method']+'|'+'|'.join(f"{row[v]:.6f}" for v in ['AbsRel','RMSE','near_AbsRel','far_AbsRel','p95_change','selection_objective'])+'|')
        lines += ['', '完整流程在各外层训练部分内部选择函数族、共同/逐图参数、特征与正则，再评价外层组；全795部署重拟合没有用于外层计分。二级训练使用排除本折的基础曲线。',
                  '', '内部交叉拟合基础曲线固定采用004风险配方；5个最终外层基础模型复用既有004，各自只使用其训练部分。少数基础超参数因旧004内层选择不同而存在轻微过程差别；这是继续开发证据，不包装为全新独立验证。',
                  '', '逐图采用强度为原深度与共同曲线的凸组合；残差倍率限于±12%；双系数曲线在最终截断前保留严格正的最坏斜率下界，截断后图内非递减。约束控制数值改幅和排序，不保证未知GT上每图不退步。',
                  '', '场景字段等权结果为敏感性诊断；249个字段组的物理独立性未完全保证。五折训练集重叠，不能将五个折当成独立重复实验。所有ID451标签、mask、权重保留。',
                  '', 'paired_comparisons.csv包含对原预测、004及对应共同参数的配对比较；scene_changes.csv保留所有场景的得失，fold_changes.csv保留五折差异，image_changes.csv保留逐图变化，coefficient_summary.csv记录幅度与饱和情况。近远统计按GT分段，运行时只用预测和可选RGB。','']
        (folder/'EVIDENCE.md').write_text('\n'.join(lines),encoding='utf-8')
        finish(folder,meta,dict(paired=paired,summary=table,evidence='EVIDENCE.md',source_result_sha256=sha(source/'result.json'),
            final_result_sha256=sha(final/'result.json'),ID451_included=True,no_test_access=True))
        print(json.dumps(safe(table),ensure_ascii=False,indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
