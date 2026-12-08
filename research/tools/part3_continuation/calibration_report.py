"""Standalone Chinese calibration report from immutable saved metrics only."""
from __future__ import annotations
from core import *
import argparse,html

LABELS={'baseline':'原预测','004':'共同距离曲线004','strength_common':'共同采用强度','strength_adaptive':'逐图采用强度',
        'residual_common':'共同残差倍率','residual_adaptive':'逐图残差倍率','joint_common':'共同双系数','joint_adaptive':'逐图双系数',
        'nested_selected':'完整内层选择程序','risk_strict':'内层严格伤害预算','risk_balanced':'内层放宽15%伤害预算','joint_half_diagnostic':'固定半幅机制诊断'}

def paired_table(records):
    rows=['|逐图机制|参考|平均AbsRel变化|场景字段等权变化|改善/退步图数|改善场景字段数|同图近改善远退步|',
          '|---|---|---:|---:|---:|---:|---:|']
    for family in ['strength','residual','joint']:
        method=family+'_adaptive'
        for reference in [family+'_common','004']:
            v=next(row for row in records if row['method']==method and row['reference']==reference)
            rows.append('|'+LABELS[method]+'|'+LABELS[reference]+'|'+
                f"{float(v['mean_change']):+.9f}|{float(v['scene_equal_mean_change']):+.9f}|"+
                f"{v['improved_images']}/{v['worsened_images']}|{v['improved_scene_fields']}/{v['scene_fields']}|{v['same_image_near_better_far_worse']}|")
    return rows

def fold_table(records,risk_records):
    rows=['|外层折|采用强度Δ均值/远段|残差倍率Δ均值/远段|双系数Δ均值/远段|严格风险Δ均值/远段|','|---|---:|---:|---:|---:|']
    for fold in range(5):
        row=[str(fold)]
        for family in ['strength','residual','joint']:
            v=next(v for v in records if v['method']==family+'_adaptive' and v['reference']=='004' and int(v['fold'])==fold)
            row.append(f"{float(v['AbsRel_change']):+.6f} / {float(v['far_AbsRel_change']):+.6f}")
        v=next(v for v in risk_records if v['method']=='risk_strict' and v['reference']=='004' and int(v['fold'])==fold)
        row.append(f"{float(v['AbsRel_change']):+.6f} / {float(v['far_AbsRel_change']):+.6f}")
        rows.append('|'+'|'.join(row)+'|')
    return rows

def selected_table(parameters,choices):
    rows=['|方法|外层0|外层1|外层2|外层3|外层4|全795部署|','|---|---|---|---|---|---|---|']
    for method in [f'{family}_{kind}' for family in ['strength','residual','joint'] for kind in ['common','adaptive']]:
        row=[LABELS[method]]
        for partition in [*[parameters['outer'][str(i)] for i in range(5)],parameters['deployment']]:
            c=partition[method]['selected'];feature=c['feature_set'] or '共同'
            row.append(f"{feature}; λ={c['regularization']:g}; 远权={c['far_weight']:g}")
        rows.append('|'+'|'.join(row)+'|')
    rows += ['', '完整程序各分区的选择：'+ '；'.join(f"{('全795部署' if k=='all' else '外层'+k)}→{LABELS[v['method']]}" for k,v in choices.items())+'。']
    return rows

def coefficient_table(records):
    rows=['|模型|系数|最小值|P10|中位数|P90|最大值|距边界1%以内比例|','|---|---|---:|---:|---:|---:|---:|---:|']
    for v in records:
        if v['fold']!='all':continue
        family=v['method'].split('_',1)[0];number=int(v['coefficient'])
        label='α' if family=='strength' else ('c' if family=='residual' else ['近段u','远段v'][number])
        rows.append('|'+LABELS[v['method']]+'|'+label+'|'+'|'.join(f"{float(v[key]):.6f}" for key in ['minimum','p10','median','p90','maximum'])+'|'+f"{float(v['fraction_within_one_percent_of_bound']):.2%}"+'|')
    return rows

def optimizer_table(logs,configs):
    rows=['|方法|内层拟合数|未报告成功|迭代数中位数|最大迭代数|','|---|---:|---:|---:|---:|']
    for family in ['strength','residual','joint']:
        for kind in ['common','adaptive']:
            subset=[v for v in logs if configs[v['candidate']]['family']==family and bool(configs[v['candidate']]['feature_set'])==(kind=='adaptive')]
            iterations=[v['iterations'] for v in subset]
            rows.append('|'+LABELS[family+'_'+kind]+'|'+f'{len(subset)}|{sum(not v["success"] for v in subset)}|{np.median(iterations):.1f}|{max(iterations)}|')
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--final',required=True);ap.add_argument('--risk',required=True)
    ap.add_argument('--validation',nargs='+',required=True);ap.add_argument('--name',required=True)
    ap.add_argument('--evidence',help='paired evidence run; defaults to calibration-evidence matching source numeric suffix')
    ap.add_argument('--risk-evidence',help='risk paired evidence run; defaults to calibration-risk-evidence matching risk numeric suffix')
    ap.add_argument('--recommendation',help='explicit evidence-based final recommendation, reviewed after actual results')
    ap.add_argument('--recommended-method',default='risk_strict');a=ap.parse_args()
    paths={key:OUT/getattr(a,key) for key in ['source','final','risk']}
    values={key:json.loads((path/'result.json').read_text(encoding='utf-8')) for key,path in paths.items()}
    history_paths={key:OUT/key/'result.json' for key in ['calibration-001','calibration-risk-001'] if (OUT/key/'result.json').exists()}
    verified={}
    for run in a.validation:
        validation_result=json.loads((OUT/run/'result.json').read_text(encoding='utf-8'));assert validation_result['passed']
        validation_source=json.loads((OUT/run/'run.json').read_text(encoding='utf-8'))['config']['source']
        verified[validation_source]=validation_result
    for run in [a.final,a.risk]:assert verified[run]['source_result_sha256']==sha(OUT/run/'result.json')
    folder,meta=start(a.name,'calibration',dict(source=a.source,final=a.final,risk=a.risk,validation=a.validation,
        report_only=True,saved_results_only=True,input_results_sha256={key:sha(path/'result.json') for key,path in paths.items()},
        historical_results_sha256={key:sha(path) for key,path in history_paths.items()}))
    try:
        source=values['source'];final=values['final'];risk=values['risk'];summaries=dict(final['summaries'])
        assert source['source_base_sha256']==risk['source_base_sha256'], 'mixed-source curve plots require the identical saved004 bases'
        summaries.update({key:v for key,v in risk['summaries'].items() if key not in summaries})
        source_meta=json.loads((paths['source']/'run.json').read_text(encoding='utf-8'));pixels=source_meta['config']['pixels'];maxiter=source_meta['config']['maxiter']
        rows=['|方法|AbsRel|RMSE (m)|近段AbsRel|远段AbsRel|逐图Δ P95|最差Δ|平均超额伤害|',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,s in summaries.items():rows.append('|'+LABELS.get(name,name)+'|'+'|'.join(f'{s[key]:.6f}' for key in ['AbsRel','RMSE','near_AbsRel','far_AbsRel','p95_change','worst_change','mean_harm_excess02'])+'|')
        evidence=a.evidence or ('calibration-evidence-'+a.source.rsplit('-',1)[-1])
        risk_evidence=a.risk_evidence or ('calibration-risk-evidence-'+a.risk.rsplit('-',1)[-1])
        paired=list(csv.DictReader((OUT/evidence/'paired_comparisons.csv').open(encoding='utf-8')))
        folds=list(csv.DictReader((OUT/evidence/'fold_changes.csv').open(encoding='utf-8')))
        risk_paired=list(csv.DictReader((OUT/risk_evidence/'paired_comparisons.csv').open(encoding='utf-8')))
        risk_folds=list(csv.DictReader((OUT/risk_evidence/'fold_changes.csv').open(encoding='utf-8')))
        strict_paired=next(v for v in risk_paired if v['method']=='risk_strict' and v['reference']=='004')
        coefficient_stats=list(csv.DictReader((OUT/evidence/'coefficient_summary.csv').open(encoding='utf-8')))
        joint=next(v for v in paired if v['method']=='joint_adaptive' and v['reference']=='joint_common')
        logs=json.loads((paths['source']/'fit_progress.json').read_text(encoding='utf-8'));failures=[v for v in logs if not v['success']]
        outer=json.loads((paths['source']/'parameters.json').read_text(encoding='utf-8'))
        outer_fail=[dict(outer=f,method=k,**v['fit']) for f,dd in outer['outer'].items() for k,v in dd.items() if not v['fit']['success']]
        deployment_fail=[dict(method=k,**v['fit']) for k,v in outer['deployment'].items() if not v['fit']['success']]
        risk_origin=OUT/risk['source_run'];risk_parameters=json.loads((risk_origin/'parameters.json').read_text(encoding='utf-8'))
        risk_logs=json.loads((paths['risk']/'fit_logs.json').read_text(encoding='utf-8'));risk_failures=[v for v in risk_logs if not v['success']]
        inherited_risk_fits=[]
        for partition,choices in risk['choices'].items():
            available=risk_parameters['deployment'] if partition=='all' else risk_parameters['outer'][partition]
            for profile,choice in choices.items():
                if choice['method']=='baseline':continue
                fit_info=available[choice['method']]['fit']
                inherited_risk_fits.append(dict(partition=partition,profile=profile,method=choice['method'],shrink=choice['shrink'],**fit_info))
        inherited_risk_failures=[v for v in inherited_risk_fits if not v['success']]
        risk_profiles=[key for key in ['risk_strict','risk_balanced'] if key in risk['choices']['all']]
        risk_fit_rows=['|风险分区|'+'|'.join(LABELS[key]+'方法/收缩/优化状态' for key in risk_profiles)+'|',
            '|---|'+'---|'*len(risk_profiles)]
        for partition in ['0','1','2','3','4','all']:
            row=['全795部署' if partition=='all' else '外层'+partition]
            for profile in risk_profiles:
                choice=risk['choices'][partition][profile]
                entry=next((v for v in inherited_risk_fits if v['partition']==partition and v['profile']==profile),None)
                state='原预测回退' if entry is None else ('成功' if entry['success'] else '未成功')+f"({entry['iterations']})"
                row.append(f"{LABELS[choice['method']]} / {choice['shrink']:g} / {state}")
            risk_fit_rows.append('|'+'|'.join(row)+'|')
        for k in ['joint_adaptive',*risk_profiles]:
            s=summaries[k];assert np.isfinite([s['AbsRel'],s['far_AbsRel'],s['mean_harm_excess02']]).all()
        precision=summaries['joint_adaptive'];strict=summaries['risk_strict']
        risk_scope=(f"风险版沿用`{risk['source_run']}`的图像条件模型；它与本轮`{a.source}`精炼版并列比较，没有把旧收缩系数直接套到新模型并冒充已评价成果。"
            if risk['source_run']!=a.source else '风险版与精度版使用本轮同一来源图像条件模型，风险幅度另在内层选择。')
        recommendation=('一般开发演示优先使用严格伤害预算版：它保留主要精度收益，并降低平均超额伤害。'
            if strict['AbsRel']<=precision['AbsRel']+.0005 and strict['mean_harm_excess02']<precision['mean_harm_excess02'] else
            '精度版和严格伤害预算版并列保留：按具体应用对平均误差和尾部代价的要求选择，不能宣称一个全面胜出。')
        if precision['far_AbsRel']<strict['far_AbsRel']:recommendation+='若优先远段平均精度，可使用未收缩双系数精度版，并明确其尾部代价。'
        if a.recommendation:recommendation=a.recommendation
        available_paths={**final['model_paths'],**risk['model_paths']};recommended_path=available_paths[a.recommended_method]
        recommended_model={**final['deployment'],**risk['deployment']}[a.recommended_method]['model']
        cli_inputs="  --depth '<原预测.npy>'"+(" --rgb '<对齐RGB.png>'" if recommended_model.get('requires_rgb') else '')+' `'
        comparisons=[]
        for family in ['strength','residual','joint']:
            delta=summaries[family+'_adaptive']['AbsRel']-summaries[family+'_common']['AbsRel']
            comparisons.append(f"{LABELS[family+'_adaptive']}相对对应共同对照的平均AbsRel变化{delta:+.9f}")
        history_lines=[]
        if a.source!='calibration-001' and len(history_paths)==2:
            original=json.loads(history_paths['calibration-001'].read_text(encoding='utf-8'))
            old_risk=json.loads(history_paths['calibration-risk-001'].read_text(encoding='utf-8'))
            history_lines=['### 已有阶段与本轮精炼的具体差异','',
                '|阶段|AbsRel|RMSE|远段AbsRel|逐图Δ P95|最差Δ|平均超额伤害|','|---|---:|---:|---:|---:|---:|---:|']
            for label,s in [('1024像素首版双系数',original['summaries']['joint_adaptive']),('首版来源严格预算',old_risk['summaries']['risk_strict']),
                            ('本轮4096像素双系数',precision),('当前严格预算',strict)]:
                history_lines.append('|'+label+'|'+'|'.join(f'{s[k]:.6f}' for k in ['AbsRel','RMSE','far_AbsRel','p95_change','worst_change','mean_harm_excess02'])+'|')
            first_parameters=json.loads((OUT/'calibration-001/parameters.json').read_text(encoding='utf-8'))
            first_risk_logs=json.loads((OUT/'calibration-risk-001/fit_logs.json').read_text(encoding='utf-8'))
            first_joint_failed=[f for f,d in first_parameters['outer'].items() if not d['joint_adaptive']['fit']['success']]
            history_lines += ['',f'首版来源的双系数外层{",".join(first_joint_failed)}触70次迭代上限；首版风险内部重拟合{len(first_risk_logs)}次中{sum(not v["success"] for v in first_risk_logs)}次未成功。旧数值与验证保留，但不作为充分收敛版本。',
                '', '本轮是在多个设置共同加强后得到的继续开发结果，不能把差异单独归因于像素数、布局特征或求解器之一。追加严格预算的依据是新双系数仍有平均/远段收益、其平均伤害和尾部仍有代价，以及首版风险来源的优化上限限制；未按外层微小排名重追所有风险档。','']
        lines=['# 图像条件校正：成果、取舍与部署说明','',f'生成时间（UTC）：{stamp()}。实验来源 `{a.source}`，完整内层选择 `{a.final}`，风险迭代 `{a.risk}`。',
            '', '## 已完成什么','',
            '三类可运行校正及各自共同参数对照已经完成：逐图决定004采用强度、004之后的逐图小残差倍率、图像与距离联合适应的双系数曲线。'+ '；'.join(comparisons)+'。各自的均值和尾部取舍分别判断。',
            '', '双系数模型并非每图先看GT选参数。训练阶段用训练图的直接深度误差学习小预测器；部署时只从当前预测深度和可选RGB提取特征，得到全图固定的两个系数，再按预测距离连续调整。没有额外基础网络推理，也没有使用测试集。',
            '', '## 当前建议','',recommendation+'这只是当前开发阶段的使用建议，尚非团队最终采用或正式test定版。',
            '',f"默认使用文件为`{recommended_path}`（{LABELS.get(a.recommended_method,a.recommended_method)}）。",
            '', '## 同一795张开发集的外层结果','',*rows,'',risk_scope,'',
            'AbsRel为每图有效像素 |预测−GT|/GT 的均值，再在图之间等权平均；RMSE为每图有效像素均方误差开根后，再等图权平均，单位米。各距离段只对有该段有效像素的图等权平均。表中逐图Δ为“该方法AbsRel减原预测AbsRel”，P95是变化的95分位，不是图像AbsRel本身的95分位。平均超额伤害为对每图 max(Δ−0.02,0) 等权平均。近/中/远诊断按GT的0–2、2–4、4–10米划分，仅用于评价；运行时按预测距离校正。',
            '', f'逐图双系数相对共同双系数：配对平均变化 {float(joint["mean_change"]):+.9f}，249场景字段等权变化 {float(joint["scene_equal_mean_change"]):+.9f}，改善 {joint["improved_images"]} 图、退步 {joint["worsened_images"]} 图。不是每图都改善。',
            '', '## 三种机制分别是否胜过强共同对照','',*paired_table(paired),'',
            '共同对照使用相同的函数族、直接误差目标和系数范围，只去掉图像条件。表中变化为逐图版减参考，负值表示改善；场景字段等权按249个原字段分别求均值后再等权。只有相对对应共同对照的额外收益，才支持图像条件信息有用。近改善远退步计数用于暴露同图取舍，不参与训练。',
            '', f"严格版相对004：改善{strict_paired['improved_images']}图、退步{strict_paired['worsened_images']}图，249场景字段等权变化{float(strict_paired['scene_equal_mean_change']):+.9f}，改善{strict_paired['improved_scene_fields']}个场景字段。这个程序使用自己的内层收缩选择，不能用它的结果替代未收缩完整选择程序的分数。",
            '', '各外层相对004的平均/远段变化：','',*fold_table(folds,risk_folds),'',
            '这里保留全部五折，不能用总体均值盖过某折退步。',
            '', '![均值、远段及伤害取舍](tradeoffs.png)','',
            '![受益与退步图像的实际预测曲线](example_curves.png)',
            '', '曲线图从保存的外层模型和逐图系数复原，分别展示相对004改善最多与退步最多的两张图。它们是事后选择的解释性极端示例，不能代表样本分布，也未用于选择参数。','',
            '## 三种机制与约束','',
            '1. 采用强度：在原预测与004输出间作凸组合，α在0到1之间。它能拒绝部分004校正，却不能创造004以外的距离变换。',
            '2. 残差倍率：004输出乘以1+c，c限制在±0.12。共同与逐图版本使用相同函数族、目标与预算。',
            '3. 双系数：在未最终截断的004曲线上加近段和远段两条连续基函数，各系数限制在±0.12。所有系数角点的最坏斜率均为正，最终0.001到10米截断后非递减。它能在同一图中作不同的近远修正，但不恢复空间细节。',
            '', '特征包括6个预测深度直方图特征、再加6个布局/梯度特征、再加9个RGB曝光/边缘对齐特征。固定裁剪区域为行45:471、列41:601；特征没有使用GT有效mask。标准化均值、标准差只在各训练分区拟合。',
            '', '## 开发与选择过程','',
            f'本轮使用每图{pixels}个固定缓存像素，优化上限{maxiter}次。训练直接最小化等图权AbsRel，加逐图超0.02伤害、可选远段误差、0.015 MSE与非截距系数正则；不是回归单图oracle倍率。',
            '', '五个外层按既有场景字段分组。对外层f、内层验证h，二级训练中每个目标折k的基础曲线排除f、h、k；内层验证基础曲线排除f、h。外层重拟合使用排除f、k的曲线作为二级训练输入，最终评价使用排除f的原004曲线。所有尺度曲线、特征标准化、逐图预测器与超参数选择均处于训练部分。',
            '', '完整程序在每个外层训练部分内部，从原预测、004、三类共同/逐图模型和各超参数中选择；表中“完整内层选择程序”是这个流程的外层成绩。不能事后从六条外层均值取最小值并冒充选择流程成绩。',
            '', '风险迭代是在看到首轮尾部之后追加的开发。它固定该训练分区已选出的共同/逐图双系数配置，重新内部拟合，在0、0.125、…、1九档收缩中选择，并约束内部平均超额伤害不超过内部004的预算，远段不超过原预测103%。'+
                ('本轮只接续100%的严格预算；没有重新搜索52组特征/正则，也没有重追放宽档或固定半幅诊断。' if risk_profiles==['risk_strict'] else
                 '严格预算为100%，放宽预算为115%；两个程序单独报告，不能事后看外层选其中一个再称无偏。固定半幅仅作机制诊断。'),
            '', '全795模型是部署重拟合，不是795张上的外层评价模型。它使用原五折基础预测训练二级模型，再绑定全795基础曲线；部署系数和选择见模型JSON。对其训练图直接运行得到的数值不得作为这里的外层成果。',
            '', '内层实际选中的特征、正则和远段训练权重：','',*selected_table(outer,final['outer_nested_choices']),
            '', 'depth为6个深度直方图特征，layout再加6个布局/梯度特征，rgb再加9个RGB特征。λ仅作用于非截距预测器系数。若不同分区选择不同信息，必须按实际模型需求提供输入；不能据某个外层选择推断全部部署模型都需要RGB。',
            '', '外层实际逐图系数分布：','',*coefficient_table(coefficient_stats),'',
            '分布来自各自未见该图的外层模型，不是全795部署模型在训练图上的参数。接近约束边界的比例仅说明改幅利用情况，不证明安全或最优。',
            '', '## 迭代与未收敛情况','',
            *history_lines,
            f'本轮内层拟合共{len(logs)}次，其中{len(failures)}次优化器未报告成功；外层重拟合{len(outer_fail)}次未成功，部署重拟合{len(deployment_fail)}次未成功。所有状态、迭代数及初末目标保留，未成功的数值模型仍按实际输出评价，没有删掉不利结果。详见 optimization_audit.json。',
            '',*optimizer_table(logs,source['configs']),'',
            '“成功”是优化器的停止状态，不能作为数学全局最优的证明。共同标量的迭代数是有界精炼的函数评价数，其余为L-BFGS-B迭代数，因此不同求解器的该列不能直接比较计算效率。',
            '', '1024像素首版中弱正则双系数有达到70次上限的情况，因此继续4096像素、160迭代、布局特征与针对性弱正则细化。共同强度/倍率的精确边界和直接有界共同双系数优化也在精炼版本加强；多个设置同时变化，轮间差异不能单独归因于更多像素。',
            '', f'风险版来源为`{risk["source_run"]}`，其追加内部重拟合{len(risk_logs)}次中{len(risk_failures)}次未成功。风险版继承来源模型的实际外层/部署优化状态如下。数值验证通过不等于优化充分收敛。','',*risk_fit_rows,
            '', '结果整理有一次同名模块遮蔽导致的启动ImportError，在run创建和科学计算之前发生，已修正目录优先级并登记calibration-launch-errors.json。所有已有科学输出保留。',
            '', '另一次证据整理calibration-evidence-003在输出选择表时遇到重复outer字段TypeError；失败run与堆栈保留，修正后以calibration-evidence-004另存成功结果。该错误发生在保存的科学结果之后，未修改训练、模型或逐图成绩。',
            '', '## 部署接口与复现','',
            '输入为480×640、米制、有限且正的NumPy深度；RGB模型另需同尺寸对齐RGB图片。使用原预测作为输入，不能先运行004再把结果当原预测重复校正。输出会截断到0.001至10米。',
            '', '```powershell',
            "& 'D:/test/.venvs/aiaa3201-p3-part2-py312/Scripts/python.exe' `",
            "  'D:/test/aiaa3201-project-2026/tools/part3_continuation/calibration_cli.py' `",
            cli_inputs,
            f"  --model 'D:/test/aiaa3201-project-2026/{recommended_path.replace(chr(92),'/')}' `",
            "  --output '<新输出.npy>'",'```','',
            'CLI无数据集/GT依赖，输出深度和含系数/耗时的JSON；已有输出或记录会拒绝覆盖。共同、纯深度或布局模型不要求RGB；RGB模型缺少RGB会明确拒绝。',
            '', '部署模型及单张CLI实测：','',
            '|模型|需要RGB|预测器参数数|输出系数数|验证CLI耗时(s)|文件|','|---|---|---:|---:|---:|---|']
        for run_name,run in [(a.final,final),(a.risk,risk)]:
            for name,path in run['model_paths'].items():
                model=run['deployment'][name]['model'];weights=int(np.asarray(model.get('beta',[])).size)
                dimensions=len(model.get('mid',model.get('coefficients',[])))
                elapsed=verified[run_name]['checks']['CLI_replays'][name]['runtime']['elapsed_seconds']
                lines.append('|'+LABELS.get(name,name)+'|'+('是' if model.get('requires_rgb') else '否')+'|'+
                    f'{weights}|{dimensions}|{elapsed:.4f}|`{path}`|')
        lines += ['', '参数数只统计小预测器权重，固定共同参数为0个预测器权重；共享004曲线、训练标准化统计和固定系数另外保存在JSON中。耗时为验证样图的一次CPU运行，包含特征、校正和输出NumPy保存，不含输入解码与后续哈希记录；验证统一传入RGB，因此不是各模型的独立速度基准。']
        lines += ['', '验证运行：'+ '、'.join('`'+v+'`' for v in a.validation)+'。核查了合成参数恢复、零残差/端点、最坏系数单调性、特征精确复放、模型导出一致、CLI逐数组精确一致、缺失RGB行为、拒绝覆盖和795原预测哈希。ID451原标签、mask和权重保留。',
            '', '## 结论边界','',
            '这轮建立了可运行、可导出的逐图距离曲线，并在平均误差和远段误差上给出实际额外收益。风险收缩改善平均伤害取舍，但最差单图退步仍可能高于004；任何内部预算都不保证外层或新图逐图安全。',
            '', '全部证据来自反复使用的795张development。25个基础曲线中的内部模型沿用固定004风险配方，旧外层004超参数有少量内层选择差异；249场景字段的物理独立性未完全保证。五折训练集重叠，未给显著性承诺。NYU654 test包括baseline都未运行，后续正式评价仍需固定具体版本后另行执行。',
            '', '逐图、逐场景、逐折比较、系数分布、所有内层选择和失败优化状态均保留在对应run目录；没有只选有利图，也没有按场景名称开关。','']
        report='\n'.join(lines);(folder/'REPORT.md').write_text(report,encoding='utf-8')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator,FormatStrFormatter
        chosen=['004','strength_adaptive','residual_adaptive','joint_adaptive',*risk_profiles]+(['joint_half_diagnostic'] if 'joint_half_diagnostic' in summaries else [])
        english_labels=dict(zip(['004','strength_adaptive','residual_adaptive','joint_adaptive','risk_strict','risk_balanced','joint_half_diagnostic'],
            ['004','Per-image adoption strength','Per-image residual multiplier','Per-image two-coefficient curve','Inner strict risk','Inner relaxed risk','Half-strength diagnostic']))
        english=[english_labels[key] for key in chosen]
        fig,axes=plt.subplots(1,2,figsize=(11,4.4),constrained_layout=True)
        for j,(name,label) in enumerate(zip(chosen,english)):
            s=summaries[name];marker='*' if j==0 else 'o';size=160 if j==0 else 60
            axes[0].scatter(s['AbsRel'],s['far_AbsRel'],s=size,marker=marker,label=label)
            axes[1].scatter(s['AbsRel'],s['mean_harm_excess02'],s=size,marker=marker,label=label)
        axes[0].set(xlabel='Mean image AbsRel (lower is better)',ylabel='Far-range AbsRel (lower is better)')
        axes[1].set(xlabel='Mean image AbsRel (lower is better)',ylabel='Mean excess harm beyond +0.02')
        for ax in axes:
            ax.grid(alpha=.25);ax.ticklabel_format(axis='both',style='plain',useOffset=False)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5));ax.xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
        axes[0].legend(fontsize=8,loc='best');fig.suptitle('795 development: actual outer metrics; repeated development evidence')
        fig.savefig(folder/'tradeoffs.png',dpi=170);plt.close(fig)
        coeffs=list(csv.DictReader((paths['source']/'image_coefficients.csv').open(encoding='utf-8')))
        risk_coeffs=list(csv.DictReader((paths['risk']/'image_coefficients.csv').open(encoding='utf-8')))
        original=list(csv.DictReader((paths['source']/'004.csv').open(encoding='utf-8')))
        adaptive=list(csv.DictReader((paths['source']/'joint_adaptive.csv').open(encoding='utf-8')))
        change=np.array([float(v['AbsRel'])-float(w['AbsRel']) for v,w in zip(adaptive,original)])
        examples=[int(np.argmin(change)),int(np.argmax(change))];fig,axes=plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True)
        for ax,n in zip(axes,examples):
            record=adaptive[n];idx=record['id'];fold=record['fold'];model=outer['outer'][fold]['joint_adaptive']['model'];base=model['base']
            c=np.array(json.loads(next(v['coefficients'] for v in coeffs if v['method']=='joint_adaptive' and v['id']==idx)))
            depth=np.linspace(.1,10,800);knots=np.asarray(base['knots']);vals=np.asarray(base['values']);q=np.interp(depth,knots,vals)
            near=knots*np.clip((6-knots)/4,0,1);far=knots-near;dq=c[0]*np.interp(depth,knots,near)+c[1]*np.interp(depth,knots,far)
            shrink=risk['choices'][fold]['risk_strict']['shrink']
            rc=np.array(json.loads(next(v['coefficients'] for v in risk_coeffs if v['method']=='risk_strict' and v['id']==idx)))
            if risk['choices'][fold]['risk_strict']['method']=='baseline':rq=depth
            else:rq=np.clip(q+rc[0]*np.interp(depth,knots,near)+rc[1]*np.interp(depth,knots,far),.001,10)
            ax.plot(depth,depth,color='#aab0ba',linestyle=':',label='Identity')
            ax.plot(depth,np.clip(q,.001,10),label='004');ax.plot(depth,np.clip(q+dq,.001,10),label='Image-conditioned curve')
            ax.plot(depth,rq,label=f'Actual strict risk (source {risk["source_run"]}, shrink {shrink:g})')
            ax.set(xlabel='Original predicted depth (m)',ylabel='Corrected depth (m)',title=f'ID {idx}, outer fold {fold}: AbsRel change vs 004 {change[n]:+.4f}')
            ax.grid(alpha=.25);ax.legend(fontsize=8)
        fig.savefig(folder/'example_curves.png',dpi=170);plt.close(fig)
        from markdown_it import MarkdownIt
        rendered=MarkdownIt('commonmark',{'html':False}).enable('table').render(report)
        page='<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>图像条件校正成果</title><style>body{max-width:1100px;margin:36px auto;padding:0 24px;font:17px/1.7 "Microsoft YaHei",sans-serif;color:#182432}h1,h2{line-height:1.3}table{border-collapse:collapse;font-size:14px;width:100%;display:block;overflow:auto}th,td{padding:7px 9px;border:1px solid #ccd4df}th{background:#eef3f9}pre{overflow:auto;padding:16px;background:#f2f5f8}img{max-width:100%}code{font-size:.9em}a{color:#165bac}</style><body>'+rendered+'</body></html>'
        (folder/'REPORT.html').write_text(page,encoding='utf-8');dump(folder/'optimization_audit.json',dict(inner_failed=failures,outer_failed=outer_fail,deployment_failed=deployment_fail,
            risk_inner_failed=risk_failures,inherited_risk_source_failed=inherited_risk_failures))
        finish(folder,meta,dict(report='REPORT.md',html='REPORT.html',figure='tradeoffs.png',example_curves='example_curves.png',recommended_method=a.recommended_method,
            recommended_model=recommended_path,recommendation=recommendation,source_results_sha256={key:sha(path/'result.json') for key,path in paths.items()},
            paired_evidence_sha256={key:sha(OUT/run/'result.json') for key,run in [('precision',evidence),('risk',risk_evidence)]},no_test_access=True))
        print(str(folder/'REPORT.html'),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
