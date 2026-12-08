"""Build the readable result from completed, audited run records."""
from dev_core import *

def read(path):
    return json.loads((OUT/path).read_text(encoding='utf-8'))

def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(str(x) for x in row)+' |' for row in rows])

def main():
    validation=read('validation.json')
    assert validation['standalone_reproduction_commands']==15
    runs=[json.loads(p.read_text(encoding='utf-8')) for p in OUT.glob('*/run.json')]
    assert not any(r['status']=='running' for r in runs)
    baselines=read('calibration-002/result.json')['summaries'];cal=read('calibration-004/result.json')['summary']
    app=read('application-005/result.json')['summary'];integ=read('integration-003/result.json');stereo=read('stereo-006/result.json')
    oldstereo=read('stereo-001/result.json')
    print('stereo control keys',list(oldstereo))
    depth_rows=[]
    for label,key in [('原始UniDepthV2','baseline'),('普通统一倍率','ordinary_scale'),('幂律校正','power'),('分段幂律','piecewise'),('旧连续保护曲线','taper_far3'),('平均误差优先曲线（002版）','curve_far3')]:
        if key not in baselines:continue
        v=baselines[key];depth_rows.append([label,f"{v['AbsRel']:.6f}",f"{v['RMSE']:.6f}",f"{v['far_AbsRel']:.6f}"])
    depth_rows.append(['本轮推荐：逐图伤害控制曲线',f"{cal['AbsRel']:.6f}",f"{cal['RMSE']:.6f}",f"{cal['far_AbsRel']:.6f}"])
    app_rows=[]
    for key,label in [('naive','普通高斯合成'),('protected_old','原有背景取色保护'),('soft_old','只改背景取色'),('protection_only','只加强主体保留'),('recommended','两部分一起：最终推荐')]:
        v=app[key]['all'];app_rows.append([label]+[f"{v[m]:.6f}" for m in ['foreground_RGB_change','band_leak_attribution','reference_band_L1','reference_all_L1']]+[f"{100*v['far_background_blur_weight']:.2f}%"])
    int_rows=[]
    for key,label in [('raw_old','原深度＋旧应用'),('raw_new','原深度＋新应用'),('corrected_old','校正深度＋旧应用'),('corrected_new','校正深度＋新应用')]:
        v=integ['summary'][key]['all'];int_rows.append([label]+[f"{v[m]:.6f}" for m in ['foreground_RGB_change','reference_band_L1','reference_all_L1']])
    b=baselines['baseline'];a=app['recommended']['all'];ao=app['protected_old']['all'];ss=stereo['summary']['nested_recommended']
    reductions=dict(depth_AbsRel_percent=100*(1-cal['AbsRel']/b['AbsRel']),depth_RMSE_percent=100*(1-cal['RMSE']/b['RMSE']),far_increase_percent=100*(cal['far_AbsRel']/b['far_AbsRel']-1),application_foreground_percent=100*(1-a['foreground_RGB_change']/ao['foreground_RGB_change']),application_leak_percent=100*(1-a['band_leak_attribution']/ao['band_leak_attribution']),stereo_MAE_percent=100*(1-ss['MAE_px']/2.441807818412781))
    metrics=dict(calibration=cal,application={k:v['all'] for k,v in app.items()},integration={k:v['all'] for k,v in integ['summary'].items()},stereo=stereo['summary'],relative_changes=reductions)
    dump(OUT/'DELIVERY_METRICS.json',metrics)
    sigma_rows=[]
    allapp=list(csv.DictReader((OUT/'application-005/per_case.csv').open()))
    for sigma in [8,16]:
        for var,label in [('protected_old','旧应用'),('recommended','新应用')]:
            rr=[r for r in allapp if r['variant']==var and int(float(r['sigma']))==sigma]
            sigma_rows.append([str(sigma),label]+[f"{np.mean([float(r[m]) for r in rr if r[m]!='']):.6f}" for m in ['foreground_RGB_change','band_leak_attribution','reference_band_L1','reference_all_L1']])
    sensitivity=read('application-sensitivity-001/result.json')['summary']
    sensitivity_ok=all(v['all']['foreground_RGB_change']<sensitivity['protected_old']['all']['foreground_RGB_change'] and v['all']['band_leak_attribution']<sensitivity['protected_old']['all']['band_leak_attribution'] for k,v in sensitivity.items() if k!='protected_old')
    content=f'''# Project 3：Part 3 成果开发结果与使用说明

版本：2026-11-11。本文件是本轮正式开发的统一入口，接续《Part3成果开发与优化计划》。前两轮“小试”和本轮中途版本作为历史记录保留；当前应使用本文指向的推荐配置。

## 1. 这次已经实际做成了什么

三条成果线都已有可运行代码、固定配置、优化记录和开发核查。现在可以拿着成果与组员讨论采用哪条，不需要再从“有没有方向”开始。

| 成果 | 输入与输出 | 这次推进到了哪里 |
|---|---|---|
| 深度校正 | 现有米制预测深度 → 校正后的深度 | 做成连续单调曲线，优化平均误差、远处退步和个别图片受损的取舍；完成795张分组开发核查 |
| 背景虚化应用 | RGB＋预测深度＋对焦位置/距离 → 虚化图和前后对照 | 把“背景从哪里取颜色”和“主体保留多少”分开控制；修正早期副作用，固定版本后完成795张、两种虚化强度的核查 |
| 单目补双目缺口 | 双目视差＋同一左图的单目相对逆深度 → 补全视差 | 改进锚点对齐和局部残差传播；完成15个场景的家族分组核查，原来有效的双目像素保持原值 |

**建议带去讨论的组合仍是“校正作为主要量化改进候选，虚化作为应用成果”。** 双目补全也已有实质提升，作为另一条成果带去讨论；它用了双目额外输入，不能冒充RGB单目模型提升。应用与校正分别成立，也不意味着把两者串起来每项都会更好。

这些是开发结果，**还不是654张NYU test上的最终成绩，也不是团队已经拍板的最终选题**。

## 2. 深度校正：有提升，并且把代价一起优化了

### 原来问题是什么，我们做了什么

原始模型的距离有系统偏差。简单把所有距离统一乘一个数能降平均误差，却会明显伤害远处；只追求总体均值，还可能让一部分本来不错的图变差。

本轮使用一条连续、单调的距离映射：例如原预测2米和5米分别映射到新的距离，中间连续插值，不能把前后顺序颠倒。拟合时同时考虑总体误差、远处误差、曲线平滑和逐图退步。这里用了development标签拟合小校正模型，不能说“完全没有训练/拟合”；运行新图时只用预测深度和固定曲线，不需要它的GT。

### 795张开发图的比较

AbsRel是相对距离误差，RMSE是米制误差指标，两者越低越好；远处指GT距离4米及以上。每张图等权。

{table(['方法','AbsRel ↓','RMSE（米）↓','远处AbsRel ↓'],depth_rows)}

推荐版相对原始预测，AbsRel降低约**{reductions['depth_AbsRel_percent']:.2f}%**，RMSE降低约**{reductions['depth_RMSE_percent']:.2f}%**；delta1从88.42%到90.10%。远处平均误差增加约**{reductions['far_increase_percent']:.2f}%**，比普通倍率造成的远处损失小。近处AbsRel从0.167722到0.137535，中距离从0.105648到0.100391。它不是每个距离分项都优于每个对照，例如普通倍率的近处误差更低。

推荐版530张图改善、265张退步；逐图误差变化的95百分位为+0.035430，最坏退步+0.057722。因此，不能说“修好了每张图”。平均误差优先版的总体AbsRel可做到约0.102294，但其退步尾部较重（95百分位约+0.047874）；本轮推荐牺牲一点平均精度，换取更好的RMSE和较轻的图间伤害尾部。

**内部远处约束不是保证书。** 最终总体远处增幅较小，但个别外层组仍超过3%；它不保证每张图、每个房间或新数据都不退步。它也只调距离数值，不能修复玻璃、过曝、错误物体边界或RGB/GT配准问题。

### 确实做过哪些优化

先解决内层远处统计与余量不匹配的问题，再提高拟合抽样/分箱精度，比较普通倍率、幂律、分段曲线和旧连续保护，最后加入逐图伤害惩罚。2048与4096抽样的无伤害惩罚版结果接近（AbsRel约0.102294与0.102305），不是只靠某次抽样偶然选到漂亮数字。当前固定推荐是calibration-004。

5个外层组分别用其他组拟合，并在训练组内部选择参数；最终再用全部795张拟合一份可部署配置。表中是外层开发核查成绩，不能拿最终重拟合的训练成绩替换它。分组依据NYU场景名并合并部分同房间后缀，尚不能保证完全物理独立；这些图也已被反复观察，因此仍只能称开发证据。

## 3. 虚化应用：做成可运行版本，收益和副作用都核查了

### 做法为什么改变了

旧方法在做背景模糊时，主体的颜色可能被带进背景，在边缘形成灰雾；而单纯扩大主体保护区又可能留下不自然的轮廓。

这次把两件事分开：第一，取背景颜色时更少采到主体；第二，合成时适当加强模型原本已认为是前景的部分。最终采用背景权重平方取色，加连续前景保留增强（power=1，strength=0.5），没有使用整体推移对焦距离的中途版本。它不是重新识别主体，也不会修改预测深度。

**中途shift版在全量核查中边界参考变差，已经被替换。** 不能把application-003或visual-001当成本轮最终应用；最终量化结果是application-005，展示图是visual-002。

### 固定配置后，全795张、sigma=8与16的结果

前景RGB改动是本应保留主体被改动的程度；串色归因估计背景合成中混入前景的份额；参考差是与“用GT几何运行旧渲染器”生成的图相差多少。前四项越低越好，但它们都不能替代人眼偏好。最后一项是远处背景采用模糊图的混合权重，防止通过“少虚化一切”刷好前景指标。表中两种强度等权合并，不是1590张独立图片；某图没有对应诊断区域时，该项不计入区域均值，不是把空区域计为零。

{table(['方法','主体RGB改动 ↓','串色归因 ↓','边界参考差 ↓','全图参考差 ↓','远处模糊权重'],app_rows)}

推荐版相对原有保护，主体改动减少约**{reductions['application_foreground_percent']:.2f}%**，串色归因减少约**{reductions['application_leak_percent']:.2f}%**。两个模块都保留了单独对照，不能把全部收益归给某一个模块。

两种强度分开如下，避免只报合并均值：

{table(['sigma','版本','主体改动 ↓','串色归因 ↓','边界参考差 ↓','全图参考差 ↓'],sigma_rows)}

固定版本后，又在160张开发图核查附近的power=0.8/1/1.2和strength=0.35/0.5/0.65。九组配置的主体改动、串色归因均比旧保护低：**{'是' if sensitivity_ok else '否'}**。更强保护通常继续减少主体改动，但会增加边界参考差并减弱部分背景虚化；这说明存在稳定的取舍，不代表某个参数在全部指标上最优。本轮没有根据这轮稳定性结果重新选择固定配置。

### 实际看图后，应该怎样描述

已核看最终版完整图及对应局部：ID353是钢琴场景，琴体略清晰，但琴腿周围灰雾仍在；ID623桌沿略改善，椅子仍被明显虚化；ID145笔记本略清晰；ID1060床前景差别小，不能宣称人眼整体明显更好。早期硬块没有在这些最终示例里重现，但光晕/深度错判并未解决。

GT几何参考不是相机拍摄的真实光学GT，且参考由旧合成器生成，天然会偏向旧方法；串色归因也只是可解释的诊断。可以说数值诊断改善、部分主体更清楚，不能说已经证明“真实光学效果最好”或“所有人一定更喜欢”。用户若要选最终演示画面，仍应按自然程度核看这些对照，而不用再靠猜深度图颜色。

## 4. 双目补全：同覆盖率下误差下降，四个场景仍退步

双目原本能给出一部分有效视差，缺口用单目结构补。本轮先让锚点的空间/数值分布更均衡，再做稳健对齐，减少单面墙主导尺度；随后把可靠锚点上的残差沿RGB和单目结构支持传播，只改缺口。支持不足或出现非法值时按固定规则回退，原有效双目值完全不变。

不是只调了一次：比较锚点策略、传播范围/强度、带边界扩散、无边界Gaussian对照及筛选方式。stereo-005暴露了“分析缓存与部署fallback不一致”的错误，失败记录保留；stereo-006已让筛选、计分和实际入口都使用相同fallback，并逐场景核对实际输出。

| 同100%覆盖率的比较 | 平均绝对误差（像素）↓ | 新补区域误差（像素）↓ |
|---|---:|---:|
| 旧单目补全 | 2.441808 | 3.789963 |
| 新版：留场景家族外层核查 | {ss['MAE_px']:.6f} | {ss['added_MAE_px']:.6f} |
| 全15场景重拟合配置的训练拟合值 | 2.068763 | 2.691669 |

**主张提升使用外层2.182569，不能用重拟合的2.068763冒充外层成绩。** 外层相对旧版平均误差减少约{reductions['stereo_MAE_percent']:.2f}%，15场景中11个改善；Piano、PianoL、Pipes、Teddy退步。原有效区误差始终是1.865570，收益来自补洞区。最近邻/同行填补也作为基础对照保留，不能只与空白缺口比较。

外层按场景家族留出，同家族如Piano/PianoL放在一起；内层决定传播场和强度。最终部署配置由全部15场景重拟合：heat10000、strength=2.3。Gaussian40全量拟合误差2.066686略低于heat的2.068763，但内层家族核查为heat 2.088147、Gaussian 2.101851，因此按核查规则选heat；不能声称“边界约束任何时候都胜过简单Gaussian”。

这条有真实输入条件：需要双目视差、锚点掩码和同一左图的单目相对逆深度。它不是NYU单张RGB模型的公平替换；作为课程主改进是否适合，要与组员结合老师要求决定。

## 5. 校正接虚化：不能默认组合后全胜

在160张开发图、sigma=16下，先从原预测选一次对焦距离，然后四种组合都固定同一米制对焦距离；校正使用外层模型，避免每组重新选焦点造成不公平。

{table(['组合','主体改动 ↓','边界参考差 ↓','全图参考差 ↓'],int_rows)}

校正使前后景阈值分类误差从0.120564到0.100398：漏保护前景减少，但把背景误当成前景的比例从0.036905升到0.066929。组合版主体保留较好，全图参考差也低于原深度＋旧应用；**但是组合版边界参考差高于原深度＋新应用，甚至高于原深度＋旧应用。** 所以量化深度改善不自动等于应用边界改善，不能把两个独立成果强行包装为全面更好的串联系统。

## 6. 实际怎么运行，文件到哪里找

通常先看本文，需要代码时再看[技术README](../tools/part3_development/README.md)。不用逐个翻实验日志。

| 需要找什么 | 当前文件/目录 |
|---|---|
| 推荐配置与证据绑定 | [CURRENT_METHODS.json](part3/development-20261111/CURRENT_METHODS.json)；内含文件SHA，防止混版 |
| 校正推荐模型 | part3/development-20261111/models/depth_recommended.json |
| 应用推荐模型 | part3/development-20261111/models/application_recommended.json |
| 双目推荐模型 | part3/development-20261111/models/stereo_recommended.json |
| 校正原图/GT/原预测/新版对照 | [technical-figures-001](part3/development-20261111/technical-figures-001/)；包括改善、普通、最坏退步和ID451 |
| 应用最终完整图和裁剪对照 | [visual-002](part3/development-20261111/visual-002/)；先看application_0353_full.jpg，再看同ID的crop |
| 双目得失图 | technical-figures-001中的Jadeplant、Piano、Teddy及hole_errors图 |
| 实际入口复跑与可直接参考的输入 | [reproduction-003](part3/development-20261111/reproduction-003/) |
| 完整核查 | [validation.json](part3/development-20261111/validation.json)、validation-001/tests.txt |
| 每次优化/失败来源 | 各run.json、source_snapshot、events.jsonl；以本表的最终run为准 |

在项目根目录，把下面python换成现有环境 D:/test/.venvs/aiaa3201-p3-part2-py312/Scripts/python.exe：

    python tools/part3_development/run.py calibrate --depth input.npy --output corrected.npy
    python tools/part3_development/run.py blur --rgb image.png --depth input.npy --focus-m 2.5 --sigma 16 --output blur.png
    python tools/part3_development/run.py stereo --rgb left.png --disparity stereo.npy --relative mono_relative.npy --trusted trusted.npy --calibration calib.json --output complete.npy

虚化也支持用 --focus-point x y 选择图上像素对焦。深度为米制H×W数组；RGB与深度尺寸一致。双目输入/输出是像素视差，relative为相对逆深度，calib.json记录doffs、ndisp、focal_px、baseline（毫米）；补全入口本身不重新运行SGBM或DAv2。输出旁会保存输入/配置哈希与元数据，虚化同时导出原RGB/虚化前后对照；拒绝覆盖已有结果。

## 7. 做到哪一步，哪些还留待后续

本轮已完成代码实现、多轮参数与机制优化、强简单对照/组件对照、795张应用和校正核查、15场景双目核查、固定焦点组合核查，以及15条真实CLI复跑和7项不变量检查。源码编译、JSON、输出完整性、原文件哈希均通过。最终审计前有{validation['completed_runs']}次实验/核查成功，随后交付审计通过；失败run {', '.join(validation['failed_runs_preserved'])}保留，不能误当最终结果。

计算使用本机CPU和已有预测缓存，没有新基础模型训练或推理；development标签参与了小曲线、标量与参数选择。原795预测、数据集文件和split文件SHA不变，ID451仍用原标签/mask/权重参与，未解码或评估NYU test行。读取整个HDF5文件计算完整性哈希，不等于解码其中test数据做实验。

方法本身计时：480×640校正中位约{validation['timings']['calibration']['median_seconds']*1000:.2f}毫秒，虚化约{validation['timings']['application']['median_seconds']*1000:.2f}毫秒；双目示例约{validation['timings']['stereo']['seconds']:.2f}秒。前两项不含磁盘/基础模型推理，双目包含入口加载等开销但不含SGBM/DAv2推理，不能当成完整系统速度。环境、复用commit和来源在environment_and_reuse.json；这些经典组件的实现/组合不是未经查证的学术首创声明。

下一步是把三条成果和取舍带去周四讨论，决定课程主线、展示叙事与双方后续工作。654张正式test、最终共同方案、pre/PPT/录制和最终报告仍未完成；本轮没有自动推仓库、联系组员或使用共享服务器。课程时间信息仍以老师新答复为准。

这里的“完成优化”指：已针对实际问题进行了多轮改进，并完成当前数据范围的对照核查和可运行交付。没有宣称数学全局最优、每张图都改善或已经完成整个课程Project。
'''
    report=ROOT/'outputs/Project3_Part3成果开发结果与使用说明_2026-11-11.md'
    report.write_text(content,encoding='utf-8')
    manifest_data=dict(version='2026-11-11 development delivery',created_utc=stamp(),report=str(report.relative_to(ROOT)),method_source_sha256={str(p.relative_to(ROOT)):legacy.sha(p) for p in (ROOT/'tools/part3_development').glob('*.py')},
        models={p.name:dict(path=str(p.relative_to(ROOT)),sha256=legacy.sha(p)) for p in (OUT/'models').glob('*.json')},
        evidence=dict(calibration='calibration-004',calibration_controls='calibration-002',application='application-005',application_sensitivity='application-sensitivity-001',stereo='stereo-006',integration='integration-003',application_visual='visual-002',technical_figures='technical-figures-001',reproduction='reproduction-003',validation='validation-001'),
        superseded_application=dict(run='application-003',visual='visual-001',reason='shift changed boundary reference adversely; final is foreground_boost'),
        boundary='Repeatedly inspected development only. No decoded/evaluated NYU654 test rows. ID451 original labels, mask, weight kept.',
        report_sha256=legacy.sha(report),validation_sha256=legacy.sha(OUT/'validation.json'))
    dump(OUT/'CURRENT_METHODS.json',manifest_data)
    temp=ROOT.parent/'temp/aiaa3201-project-2026-current-response.md'
    visible=content.replace('(../tools/',f'({ROOT.as_posix()}/tools/').replace('(part3/',f'({ROOT.as_posix()}/outputs/part3/')
    temp.write_text(visible,encoding='utf-8')
    event('formal_result_written',report=str(report.relative_to(ROOT)),index='CURRENT_METHODS.json',comment='stereo-006 metadata typo 0-.4 means actual 0-4, code linspace(0,4,81); original record retained')
    print(json.dumps(dict(report=str(report),characters=len(content),relative_changes=reductions),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
