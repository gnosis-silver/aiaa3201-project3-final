"""Final CSV/hash/report review without decoding predictions, RGB or GT."""
from core import *


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    report=OUT/'application-report-001';full=OUT/'application-full-002';package=OUT/'application-delivery-001'
    required=['application-full-002','application-integration-002','application-cli-validation-003',
        'application-source-equivalence-001','application-integrity-002','application-delivery-001',
        'application-failures-001','application-report-001']
    bound={str((OUT/name/'result.json').relative_to(ROOT)):sha(OUT/name/'result.json') for name in required}
    bound.update({str((full/'per_case.csv').relative_to(ROOT)):sha(full/'per_case.csv'),
                  str((report/'REPORT.md').relative_to(ROOT)):sha(report/'REPORT.md'),
                  str((report/'BRIEF.md').relative_to(ROOT)):sha(report/'BRIEF.md')})
    folder,meta=start('application-review-001','application',dict(input_sha256=bound,
        no_array_or_image_decode=True,no_test_access=True,review_only_no_reselection=True))
    try:
        assert all(read(OUT/name/'run.json')['status']=='completed' for name in required)
        result=read(full/'result.json');expected=set(manifest()['development_ids'])
        assert len(result['processed_ids'])==795 and set(result['processed_ids'])==expected and 451 in expected
        with (full/'per_case.csv').open(encoding='utf-8',newline='') as f:records=list(csv.DictReader(f))
        assert len(records)==795*2*2*4
        keys=[tuple(r[k] for k in ['id','protocol','sigma','variant','context']) for r in records]
        assert len(set(keys))==len(keys) and {r['context'] for r in records}=={'raw'}
        variants={'old005','recommended','matched_simple','matched_local'}
        groups={}
        for r in records:groups.setdefault((r['id'],r['protocol'],r['sigma']),set()).add(r['variant'])
        assert len(groups)==795*2*2 and all(v==variants for v in groups.values())
        fields=['foreground_RGB_change','focus_neighborhood_RGB_change','background_overprotection',
                'band_leak_attribution','reference_band_L1','far_background_blur_weight',
                'focus_neighborhood_background_overprotection','far_background_gradient',
                'far_background_RGB_change','mean_blur_weight']
        max_summary_error=0.;blur_ratios={}
        for key,entry in result['summary'].items():
            protocol,context,variant,sigma=key.split('/')
            rr=[r for r in records if (r['protocol'],r['context'],r['variant'],r['sigma'])==(protocol,context,variant,sigma[5:])]
            assert len(rr)==795
            for field in fields:
                vals=[float(r[field]) for r in rr if r[field]!='']
                assert vals and entry['all'][field] is not None
                max_summary_error=max(max_summary_error,abs(float(np.mean(vals))-entry['all'][field]))
            old=result['summary'][f'{protocol}/raw/old005/{sigma}']['all']
            blur_ratios[key]=entry['all']['far_background_blur_weight']/old['far_background_blur_weight']
        assert max_summary_error<1e-12 and min(blur_ratios.values())>=.98
        matching=read(report/'control_matching.json')
        assert all(v['max_mean_opacity_error']<2e-5 for v in matching.values())
        assert matching['matched_local']['max_soft_support_area_error']<1e-4
        markdown=(report/'REPORT.md').read_text(encoding='utf-8').splitlines();table_width=None;tables=0
        for line in markdown:
            if line.startswith('|'):
                width=len(line.split('|'))-2
                if table_width is None:table_width=width;tables+=1
                assert width==table_width,('table width',line)
            else:table_width=None
        for rel,digest in read(package/'FILES.json').items():assert sha(package/rel)==digest,rel
        source=Path(__file__).parent
        assert sha(source/'application_render.py')==sha(package/'runtime/application_render.py')
        cli=(source/'application_cli.py').read_text(encoding='utf-8')
        cli=cli.replace("MODEL=ROOT/'outputs/part3/continuation-20261112/models/application_continued_002.json'",
                        "MODEL=Path(__file__).with_name('application_continued_002.json')")
        assert cli==(package/'runtime/application_cli.py').read_text(encoding='utf-8')
        for name in ['application_continued_002.json','application_matched_simple_control.json','application_matched_local_control.json']:
            assert sha(OUT/'models'/name)==sha(package/'runtime'/name)
        score=read(report/'full_objective.json');winners={}
        for protocol in ['fixed_metric','same_click']:
            for sigma in [8,16]:
                key=f'{protocol}/sigma{sigma}'
                winners[key]=min(variants,key=lambda v:score[key+'/'+v])
        assert set(winners.values())=={'matched_simple'}
        active=[]
        for path in OUT.glob('application-*/run.json'):
            run=read(path)
            if run['name']!=meta['name'] and run['status']=='running':active.append(run['name'])
        assert not active,active
        checks=dict(full795_unique=True,ID451_included=True,records=len(records),no_duplicate_case_keys=True,
            all_controls_every_protocol_sigma=True,summary_recomputed_max_error=max_summary_error,
            minimum_far_blur_ratio=min(blur_ratios.values()),controls_match=True,
            markdown_table_widths_valid=tables,standalone_files_hashes_valid=True,
            current_renderer_and_export_identical=True,CLI_only_export_change_default_model_path=True,
            no_application_runs_remaining=True,no_arrays_images_GT_decoded=True)
        lines=['# 应用端最终复核与交接','',
            '795张、两档sigma、两种焦点协议与全部四种方法已完成。冻结的连接保护002及两种强简单对照均可独立运行。参数未从全795或失败图重新选择。','',
            '完整数值： [REPORT.md](../application-report-001/REPORT.md)；短稿：[BRIEF.md](../application-report-001/BRIEF.md)；运行入口：[README.md](../application-delivery-001/README.md)。','',
            '全795的声明总目标在两种协议、两档sigma上均由matched_simple（同量全局保护）胜出，matched_local也优于连接保护002。不能把002称为全指标推荐。002提供局部范围控制，属于保留程度和背景误保位置之间的取舍；保留冻结版本和两种可部署对照，不据全795结果重调配方。','',
            '| 协议（sigma16） | 方法 | 声明目标（低） | 点击邻域RGB变化（低） | 点击附近背景误保（低） | 远背景虚化权重（高） |',
            '|---|---|---:|---:|---:|---:|']
        for protocol in ['fixed_metric','same_click']:
            for variant in ['old005','matched_simple','matched_local','recommended']:
                s=result['summary'][f'{protocol}/raw/{variant}/sigma16']['all']
                lines.append(f"| {protocol} | {variant} | {score[f'{protocol}/sigma16/{variant}']:.7f} | {s['focus_neighborhood_RGB_change']:.6f} | {s['focus_neighborhood_background_overprotection']:.6f} | {s['far_background_blur_weight']:.6f} |")
        lines += ['',
            '相同005取色下增加opacity必然减少相对原图的RGB改动；795/795同点点击的前景RGB下降有这个算子性质，不能作为795次独立的质量胜利。边界L1按791张有效区域汇总：sigma16相对005仅25张下降、752张上升、14张持平。它是GT深度几何合成参考，不能直接等同真实光学或人类偏好。','',
            '已目视核对自动选出的三个边界退步极端案例（仅RGB与预测重新渲染，不再解码GT）：','',
            '- ID251：柜门及调料架附近的相似颜色/深度支持跨过相邻表面；右侧仍虚化。保护范围不等于单个语义物体，合成边界偏差明显增加。',
            '- ID653：额外支持覆盖架上瓶罐及部分细杆，但并未完整保护整个架体；大面积浴帘仍虚化。边界附近额外保留与深度阈值参考产生较大差异。',
            '- ID1171：额外支持主要是蓝色床面局部，红色毯面与床头仍软；白色枕头本已被005保留，不能归为新支持的成功。多色/多深度物体的完整范围仍未解决。','',
            '钢琴/椅子RGB点击示例只用于展示点击范围能力；钢琴细腿仍不充分，不能称语义分割或遮挡完成。','',
            '旧004外层曲线的160张衔接已完成；最终逐图校正的联合核查由root另行登记，本线没有把004衔接称作最终组合。截断10m可能无法唯一逆映射；未截断时连接保护同点击最大差约1.01e-6，naive固定宽度最大差0.02398。','',
            f"复核：`{json.dumps(checks,ensure_ascii=False)}`。独立包默认模型已实跑exit0、uint8与评估逐像素一致；14条CLI复现及12条快照等价核查均通过。原795预测、23个旧科学源文件及旧004/005模型字节审计通过；原HDF5最终哈希由root核对，不在此冒领。",'',
            '本线全部进程结束。未读取NYU654 test行，无新模型/GPU/网络/外发或输入修改。subject003消融错误、full001被替代的301张部分记录及integrity001清单缺失均保留；报告明确002修正的审计范围。','']
        (folder/'REVIEW.md').write_text('\n'.join(lines),encoding='utf-8')
        status=dict(model='models/application_continued_002.json',final_report='application-report-001/REPORT.md',
            brief='application-report-001/BRIEF.md',review='application-review-001/REVIEW.md',
            runtime='application-delivery-001/README.md',full_cases=795,sigmas=[8,16],
            all_application_processes_finished=True,scalar_objective_winners=winners,
            contribution='point-supported connected RGB/depth opacity;005 color unchanged; sampling0/layerfalse',
            stronger_simple_controls_retained=True,final_calibration_joint_check='root-owned, not claimed by this line',
            no_test_access=True)
        dump(folder/'STATUS.json',status)
        finish(folder,meta,dict(checks=checks,objective_winners=winners,far_blur_ratios=blur_ratios,status=status))
        print(json.dumps(dict(completed=meta['name'],checks=checks)))
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
