"""Assemble continued application evidence from immutable per-case records."""
from core import *
import argparse

FIELDS=['foreground_RGB_change','focus_neighborhood_RGB_change','background_overprotection',
        'band_leak_attribution','reference_band_L1','far_background_blur_weight','far_background_gradient','mean_blur_weight',
        'focus_neighborhood_background_overprotection','far_background_RGB_change']


def rows(path):
    with (path/'per_case.csv').open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def value(row,key):return float(row[key]) if row.get(key) not in [None,''] else None


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--full',type=Path,required=True);ap.add_argument('--integration',type=Path,required=True)
    ap.add_argument('--validation',type=Path,required=True);ap.add_argument('--examples',type=Path,required=True)
    ap.add_argument('--failures',type=Path,required=True)
    ap.add_argument('--selection-runs',type=Path,nargs='+',required=True);a=ap.parse_args()
    supporting={name:OUT/name for name in ['application-components-001','application-integrity-002',
        'application-source-equivalence-001','application-delivery-001']}
    for path in [a.full,a.integration,a.validation,a.examples,a.failures,*a.selection_runs,*supporting.values()]:
        assert json.loads((path/'run.json').read_text(encoding='utf-8'))['status']=='completed',path
    inputs=[a.model,a.full/'per_case.csv',a.integration/'per_case.csv',
        *[p/'result.json' for p in [a.full,a.integration,a.validation,a.examples,a.failures,*a.selection_runs,*supporting.values()]]]
    folder,meta=start(a.name,'application',dict(input_sha256={str(p):sha(p) for p in inputs},no_new_arrays_or_GT=True))
    try:
        model=json.loads(a.model.read_text(encoding='utf-8'));full=json.loads((a.full/'result.json').read_text(encoding='utf-8'))
        integrated=json.loads((a.integration/'result.json').read_text(encoding='utf-8'));validation=json.loads((a.validation/'result.json').read_text(encoding='utf-8'))
        failure=json.loads((a.failures/'result.json').read_text(encoding='utf-8'))
        audits={name:json.loads((path/'result.json').read_text(encoding='utf-8')) for name,path in supporting.items()}
        assert len(full['processed_ids'])==795 and set(full['processed_ids'])==set(manifest()['development_ids'])
        assert len(integrated['processed_ids'])==160 and 451 in full['processed_ids']
        for path in [a.full,a.integration]:
            assert json.loads((path/'run.json').read_text(encoding='utf-8'))['config']['model_sha256']==sha(a.model)
        fr=rows(a.full);ir=rows(a.integration);pairs=[];stats={}
        comparators=[v for v in ['old005','matched_simple','matched_local'] if any(r['variant']==v for r in fr)]
        lookup={(r['id'],r['protocol'],r['sigma'],r['variant']):r for r in fr if r['context']=='raw'}
        for r in fr:
            if r['context']!='raw' or r['variant']!='recommended':continue
            for comparator in comparators:
                base=lookup[(r['id'],r['protocol'],r['sigma'],comparator)]
                record={k:r[k] for k in ['id','protocol','sigma','role']};record['comparator']=comparator
                for field in FIELDS:
                    x,y=value(r,field),value(base,field);record['delta_'+field]=None if x is None or y is None else x-y
                pairs.append(record)
        for protocol in ['fixed_metric','same_click']:
            for sigma in sorted({r['sigma'] for r in fr},key=float):
                for comparator in comparators:
                    rr=[r for r in pairs if r['protocol']==protocol and r['sigma']==sigma and r['comparator']==comparator]
                    group={}
                    for field in FIELDS:
                        dd=np.array([r['delta_'+field] for r in rr if r['delta_'+field] is not None])
                        group[field]=dict(cases=len(dd),mean=float(dd.mean()),median=float(np.median(dd)),p95=float(np.quantile(dd,.95)),
                            negative=int((dd < -1e-8).sum()),positive=int((dd > 1e-8).sum()),tie=int((abs(dd)<=1e-8).sum())) if len(dd) else None
                    stats[f'{protocol}/sigma{sigma}/{comparator}']=group
        csvout(folder/'paired_cases.csv',pairs);dump(folder/'paired_stats.json',stats)
        lines=['# 应用端继续开发与核查（2026-11-12）','',
            '固定成果在点击附近增加RGB、预测深度与连接关系共同支持的保护，颜色取样沿用旧005。旧005、相同平均保护量的全局保护、相同软支持面积及平均保护量的局部高斯保护均保留为对照。结果是重复使用的development证据，未访问NYU654 test。','',
            '## 固定版本与开发过程','',f"- 模型：`{a.model}`，SHA256 `{sha(a.model)}`。",
            f"- 配置：`{json.dumps(model['config'],ensure_ascii=False,sort_keys=True)}`。",
            '- 参数只在既有explore64上选择；剩余96与额外635用于固定配置核查，均不称独立test。ID451照常计入。',
            '- 最终sampling=0、layer=false；新增取样、受限分层与GrabCut均已试验但未采用。保留005取色后，最终新增组件是点支持范围内的opacity保护。',
            '- 首轮发现绝对种子颜色容易截断多色物体；第二轮测试局部颜色连续扩展、保护预算、单独取样与受限分层，保存全部未采用配置。','']
        for p in a.selection_runs:
            r=json.loads((p/'result.json').read_text(encoding='utf-8'));s=r.get('selection') or {}
            lines += [f"### {p.name}",'',f"选定 `{s.get('selected')}`；耗时 {r.get('elapsed_seconds',0):.1f} 秒。",'',
                '| 配置 | explore64目标变化 | 背景虚化约束 |','|---|---:|---|']
            for c in s.get('comparisons',[]):lines.append(f"| {c['variant']} | {c['mean_objective_change']:.7f} | {c['background_blur_guard']} |")
            lines.append('')
        lines += ['目标为前景RGB变化 + 0.15×合成边界L1 + 0.02×背景过保，远背景虚化权重至少保留旧005的98%。上述选中是机制候选之间的选择，不代表优于另列的全部强简单对照；完整目标值在下方保留。','',
            '## 全795张，两档强度','',
            '| 协议 | sigma | 方法 | 前景RGB变化 | 点击邻域RGB变化 | 背景过保 | 前景串色 | 合成边界L1 | 远背景虚化权重 |',
            '|---|---:|---|---:|---:|---:|---:|---:|---:|']
        sigmas=sorted({r['sigma'] for r in fr},key=float)
        for protocol in ['fixed_metric','same_click']:
            for sigma in sigmas:
                for variant in [*comparators,'recommended']:
                    s=full['summary'][f'{protocol}/raw/{variant}/sigma{sigma}']['all']
                    vals=[s.get(f) for f in FIELDS[:6]]
                    lines.append(f"| {protocol} | {sigma} | {variant} | "+' | '.join('—' if v is None else f'{v:.6f}' for v in vals)+' |')
        counts={}
        for protocol in ['fixed_metric','same_click']:
            rr=[r for r in fr if r['protocol']==protocol and r['variant']=='recommended' and r['sigma']==sigmas[0]]
            counts[protocol]=dict(recorded_cases=len(rr),**{field:sum(value(r,field) is not None for r in rr)
                for field in ['foreground_RGB_change','focus_neighborhood_RGB_change','reference_band_L1','far_background_blur_weight']})
        dump(folder/'metric_valid_counts.json',counts)
        lines += ['','点击邻域为归一化半径0.12、GT距目标焦点±0.20m的区域，只是局部深度诊断，不是语义物体mask。上述量均以图像等权汇总，RGB范围0–1。','',
            f"固定米制协议记录{len({r['id'] for r in fr if r['protocol']=='fixed_metric'})}张；同点点击记录{len({r['id'] for r in fr if r['protocol']=='same_click'})}张。点击GT无效时只省略同点点击诊断，不重新选择点击位置；图像及实际渲染不因此改变。",'',
            f"每档sigma的实际指标有效图数：`{json.dumps(counts,ensure_ascii=False)}`。无对应GT区域的单项指标不参与该项均值；完整逐图分母保留于CSV。",'',
            'matched_simple按输入匹配全图评估crop的平均保护量；matched_local（如有）进一步以点击周围的平滑高斯区域匹配软支持面积和平均保护量，继续沿用005取色。这些强对照不接受GT。','',
            '| 协议 | sigma | 方法 | 点击邻域背景过保 | 远背景梯度 | 远背景RGB变化 | 全crop虚化权重 |',
            '|---|---:|---|---:|---:|---:|---:|']
        for protocol in ['fixed_metric','same_click']:
            for sigma in sigmas:
                for variant in [*comparators,'recommended']:
                    s=full['summary'][f'{protocol}/raw/{variant}/sigma{sigma}']['all']
                    lines.append(f"| {protocol} | {sigma} | {variant} | "+' | '.join('—' if s.get(f) is None else f'{s[f]:.6f}' for f in ['focus_neighborhood_background_overprotection','far_background_gradient','far_background_RGB_change','mean_blur_weight'])+' |')
        lines += ['',
            '整体前景改动和点击邻域改动并不保证连接式范围优于相同保护量的简单对照。应同时查看点击附近背景过保、背景保留虚化和轮廓集中性；完整表格保留这些取舍。','',
            '| 协议 | sigma | 方法 | 声明目标值（更低） |','|---|---:|---|---:|']
        objective={}
        for protocol in ['fixed_metric','same_click']:
            for sigma in sigmas:
                for variant in [*comparators,'recommended']:
                    s=full['summary'][f'{protocol}/raw/{variant}/sigma{sigma}']['all']
                    cost=s['foreground_RGB_change']+.15*s['reference_band_L1']+.02*s['background_overprotection']
                    objective[f'{protocol}/sigma{sigma}/{variant}']=cost
                    lines.append(f'| {protocol} | {sigma} | {variant} | {cost:.7f} |')
        dump(folder/'full_objective.json',objective)
        lines += ['',
            '## 逐图得失','', '| 协议/强度/对照 | 前景RGB平均变化量 | 下降/上升/持平 | 边界L1平均变化量 | 下降/上升/持平 |',
            '|---|---:|---|---:|---|']
        for key,s in stats.items():
            f,b=s['foreground_RGB_change'],s['reference_band_L1']
            lines.append(f"| {key} | {f['mean']:.7f} | {f['negative']}/{f['positive']}/{f['tie']} | {b['mean']:.7f} | {b['negative']}/{b['positive']}/{b['tie']} |")
        worst=sorted([r for r in pairs if r['comparator']=='old005' and r['protocol']=='same_click' and float(r['sigma'])==max(map(float,sigmas))
            and r['delta_foreground_RGB_change'] is not None and r['delta_foreground_RGB_change']>1e-8],
            key=lambda r:r['delta_foreground_RGB_change'] if r['delta_foreground_RGB_change'] is not None else -float('inf'),reverse=True)[:10]
        lines += ['', '前景RGB实际退步最大的同点点击案例（较大sigma）：'+(', '.join(str(r['id']) for r in worst) or '无（容差1e-8）')+'。纯opacity增加在相同取色下本就不会增加该项RGB改动，不能把这个性质当成全部图像质量改善。完整逐图差值见 `paired_cases.csv`。','',
            f"失败图由固定结果中实际前景退步前三、合成边界退步前三的并集自动选择；无正退步的轴省略。保存在 `{a.failures}`；仅可视化，不重新选参。ID为 "+', '.join(str(r['id']) for r in failure['cases'])+'。','',
            '## 校正与应用协调','',
            '固定米制焦点始终保留同一个米数，校正会真正改变其对应阈值。同点点击始终保留同一个像素，校正后焦点取该像素的新预测深度。协调版把过渡宽度、连接深度范围与分层间隔表达在固定单调曲线的逆坐标中；同点点击在无饱和处应保持原渲染。','',
            '| 协议 | sigma | 上下文 | 方法 | 前景RGB变化 | 背景过保 | 边界L1 | 远背景虚化权重 |','|---|---:|---|---|---:|---:|---:|---:|']
        for key,entry in integrated['summary'].items():
            protocol,context,variant,sigma=key.split('/')
            if variant not in ['old005','recommended','old005_naive_width']:continue
            s=entry['all'];lines.append(f"| {protocol} | {sigma[5:]} | {context} | {variant} | "+' | '.join(f'{s[f]:.6f}' for f in ['foreground_RGB_change','background_overprotection','reference_band_L1','far_background_blur_weight'])+' |')
        consistency={}
        for variant in ['old005','recommended','matched_simple','matched_local','old005_naive_width']:
            rr=[r for r in ir if r['context']=='calibrated_click' and r['variant']==variant]
            for name,subset in [('all',rr),('unclipped',[r for r in rr if value(r,'calibration_clip_fraction')==0])]:
                dd=[value(r,'same_click_RGB_max_from_raw') for r in subset];dd=[d for d in dd if d is not None]
                consistency[variant+'/'+name]=dict(cases=len(dd),max_RGB_difference=max(dd) if dd else None)
        dump(folder/'click_consistency.json',consistency)
        matches={}
        for control in [c for c in comparators if c.startswith('matched_')]:
            dd=[];areas=[]
            for r in fr:
                if r['variant']!=control:continue
                selected=lookup[(r['id'],r['protocol'],r['sigma'],'recommended')]
                dd.append(abs(float(r['mean_blur_weight'])-float(selected['mean_blur_weight'])))
                if control=='matched_local':areas.append(abs(float(r['supported_subject_fraction'])-float(selected['supported_subject_fraction'])))
            matches[control]=dict(cases=len(dd),max_mean_opacity_error=max(dd),max_soft_support_area_error=max(areas) if areas else None)
        dump(folder/'control_matching.json',matches)
        lines += ['',f"同点点击逐像素最大差异核查：`{json.dumps(consistency,ensure_ascii=False)}`。",'',
            '校正后深度截断到10m时无法唯一求逆，已逐图报告饱和比例。协调版不把单调校正本身当成同点点击排序改善。评价使用每张图对应的004外层曲线，未用全795部署曲线生成评价分数。','',
            '## 部署与复现','',f"CLI核查：`{json.dumps(validation['checks'],ensure_ascii=False)}`。",'',
            f"强对照匹配误差：`{json.dumps(matches,ensure_ascii=False)}`。",'',
            f"全795核查总耗时 {full.get('elapsed_seconds',0):.1f}秒，单图中位数 {full.get('median_seconds_per_image',0):.3f}秒（含两档强度、全部对照与GT诊断，非单次推理耗时）；160衔接核查总耗时 {integrated.get('elapsed_seconds',0):.1f}秒。",'',
            f"使用 `tools/part3_continuation/application_cli.py --rgb RGB.png --depth depth.npy --model {a.model} --focus-point X Y --sigma 16 --output result.png`。",'',
            '固定米制焦点改用 `--focus-m 距离 --anchor X Y`。选填 `--calibration-model` 应用于原始深度；比较固定米制前后时应保留同一个anchor。输出图、原图对照与哈希/配置/焦点协议JSON；拒绝覆盖已有结果。','',
            '独立运行包：`../application-delivery-001/README.md`，仅NumPy/OpenCV，包含两个runtime脚本、固定模型、两种强对照及RGB/预测深度示例；默认模型路径已实跑验证。','',
            f"独立运行核查：`{json.dumps(audits['application-delivery-001']['checks'],ensure_ascii=False)}`。",'',
            f"当前renderer与实际评估快照的等价核查：`{json.dumps(audits['application-source-equivalence-001']['checks'],ensure_ascii=False)}`。",'',
            f"原预测/旧科学代码/旧模型字节审计：`{json.dumps(audits['application-integrity-002']['checks'],ensure_ascii=False)}`。该审计未解码数组；HDF5原文件最终哈希由总线核查，不在此声明独立完成。",'',
            f"三张依据RGB手动点击的示例在 `{a.examples}`；示例导出未解码GT。细腿、远侧遮挡和物体内深度差仍可能漏保。",'',
            '## 适用边界','',
            '- 主体范围是点击支持的局部RGB/深度连接区域，没有语义识别保证；自动点只是固定的预测深度规则。',
            '- 相同平均保护量控制整体少虚化的混杂；远背景权重、梯度与颜色变化另行记录。相同sigma不保证有效光学PSF完全相同。',
            '- GT几何合成参考与串色归因只是诊断，不是真实光学GT、审美评分或用户偏好。前景保护、背景过保和边界代价必须一起判断。',
            '- 同一点物体的不同表面可能位于点击深度后方；按GT阈值构造的背景mask可能与“整个物体保清晰”的用户意图冲突。当前诊断不解决这个评价定义问题。',
            '- 每进程最多2线程、逐图读入；无新基础模型、外部模型、GPU推理、网络、test访问或原输入修改。','']
        lines += ['## 保留的启动/实现失败记录','',
            '- CLI核查首次在登记前加载了旧目录同名application_develop，已明确当前目录导入；事件文件保留，无科学评价受影响。',
            '- application-subject-003在代码审查中发现sampling=0仍重复了取色回退，不满足纯保护组件定义；主动停止、标为失败并保留部分记录，修复后另起004。该失败run未产生选择或用于报告结论。','']
        lines += ['- application-full-001采用被替换的临时001模型，运行301张后主动停止，partial记录完整保留；本报告只使用最终002模型的full-002。',
            '- application-integrity-001因Windows路径分隔符过滤漏掉代码清单（source_files=0），旧预测/模型检查有效，但不据其声称代码不变；002更正并核对23个旧科学源文件。','']
        report=folder/'REPORT.md';report.write_text('\n'.join(lines),encoding='utf-8')
        chosen_sigma=max(map(float,sigmas));sigma_text=str(int(chosen_sigma))
        brief=['# 应用继续开发：短证据稿','',
            '固定成果是点支持的局部保护：点击核心＋预测深度/颜色兼容＋连接关系确定范围，再提高该范围的保留。旧005取色保持；新取样与分层已做组件试验但未胜出。','',
            f"固定模型 `{a.model}`；全795两档sigma完成，ID451计入；未访问654 test。",'']
        for protocol in ['fixed_metric','same_click']:
            old=full['summary'][f'{protocol}/raw/old005/sigma{sigma_text}']['all']
            new=full['summary'][f'{protocol}/raw/recommended/sigma{sigma_text}']['all']
            brief += [f"- {protocol}、sigma{sigma_text}：前景RGB变化 {old['foreground_RGB_change']:.6f}→{new['foreground_RGB_change']:.6f}；串色 {old['band_leak_attribution']:.6f}→{new['band_leak_attribution']:.6f}；背景过保 {old['background_overprotection']:.6f}→{new['background_overprotection']:.6f}；边界L1 {old['reference_band_L1']:.6f}→{new['reference_band_L1']:.6f}；远背景虚化权重 {old['far_background_blur_weight']:.6f}→{new['far_background_blur_weight']:.6f}。"]
        brief += ['',
            f"实际指标图数见metric_valid_counts.json：`{json.dumps(counts,ensure_ascii=False)}`。点击GT无效不重选点、不改渲染。",'',
            '强对照包括相同平均保护量的全局005、相同软支持面积及平均保护量的局部高斯005。它们能胜出部分整体/局部前景指标；连接范围的作用是空间集中性，不能声称全面更好。完整表格同时列点击附近背景误保、边界与背景虚化。','',
            f"旧004衔接160张、sigma8/16已完成：同点点击逆坐标结果与raw几乎一致；固定米制焦点会改变阈值，收益与副作用分别报告。此衔接不等于最终逐图校正。CLI{validation['checks']['CLI_reproductions']}条逐像素复跑通过，独立运行包在application-delivery-001。",'',
            '残留：钢琴细腿/遮挡边缘仍漏保，多色或深度差较大的物体可能只有部分范围被支持。背景过保和部分合成边界误差会增加。GT几何参考与串色归因是诊断，不是语义物体GT、真实光学GT或用户偏好评分。','',
            f"按固定结果自动选择的退步图在 `{a.failures}`；仅用于失败分析，不重新选参。",'',
            '保留subject003零取样消融实现错误及修复、full001被替代的301张部分记录；不把未完成运行写成全量。','']
        (folder/'BRIEF.md').write_text('\n'.join(brief),encoding='utf-8')
        finish(folder,meta,dict(report=str(report),paired_stats=stats,click_consistency=consistency,
            control_matching=matches,full_objective=objective,metric_valid_counts=counts,
            full_cases=len(full['processed_ids']),ID451_included=451 in full['processed_ids'],validation=validation['checks']))
        print(json.dumps(dict(completed=a.name,report=str(report))))
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
