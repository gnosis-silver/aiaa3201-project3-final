"""Persist pilot decisions, provenance and current-reading entrypoints."""
from common import *
from datetime import timedelta
import os

REPORT='Project3_Part3探索小试结果与去留判断_2026-11-10.md'
PLAN='Project3_Part3探索实验计划与登记_2026-11-10.md'
CATALOG='Project3_Part3候选尝试方向册_会前探索用_2026-11-10.md'

def main():
    decisions={
      'A1':('retain','保留低成本倍率校正；换拟合目标的额外收益小，远处仍退化。',['calibration-001','calibration-002'],'会面比较简单倍率与更复杂映射的代价。'),
      'A2':('retain_with_tradeoff','保留近远映射候选；分段相对单倍率约1.16%总体收益，3折好2折坏，远处仍差于原输出。',['calibration-001','calibration-002'],'不宣称同时解决近远问题；共同决定是否值得复杂度。'),
      'A3':('retain_diagnostic_pause_correction','原生图内排序有效；选区滤波/百分位加权翻转尚无额外收益。',['gpu-001','gpu-002','local-001','local-002'],'保留诊断，不改正式NYU mask，暂停现有自动修错版。'),
      'A4':('pause_current_recipe','多配置后固定扩795，AbsRel略坏，暂停独立平滑主线。',['local-001','local-002','local-full-001'],'保留作对照，不继续盲增平滑。'),
      'A5':('retain_weak_support','灰度引导795张总体仅约0.08%改善、边缘带约1.2%；全彩没有更好。',['local-001','local-002','local-full-001'],'保留弱收益对照/应用辅助，不优先当主改进。'),
      'A6':('retain_application_candidate','48组受控对照减少前景颜色卷积泄漏proxy；观感不由该proxy证明。',['application-001'],'两人确认代表图是否减少串色和新增光晕，再定最终应用。'),
      'B1':('pause_current_regressor','两种特征/多正则没有稳定胜过固定倍率，尾部更差；RMSE取舍另报。',['calibration-001','calibration-002'],'暂停当前图间回归，不否定全部自适应校正。'),
      'B2':('pause_current_fusion','小集矛盾后扩795：AbsRel略坏，388图好407图坏；delta1有所提高但代价加倍推理。',['gpu-001','gpu-002','local-001','local-002','local-full-001'],'暂停当前融合配方。'),
      'B3':('pause_current_numeric_fusion','160同图输入，两锚点/多比例/gate后，两批核查AbsRel均退化。',['dav2-001'],'暂停当前数值融合；不宣称所有模型互补不可能。'),
      'B4':('retain_demo_not_priority','运动补偿比朴素平滑少明显重复轨道；变化proxy下降不能证明准确或解决严重闪烁。',['video-001','video-002'],'保留演示；若选视频主线，再补原生设置runtime与连续观感。'),
      'C1':('retain_diagnostic','15组同覆盖辅助曲线14组优于随机；Jadeplant例外；并列分数已作期望处理。',['stereo-001','stereo-002'],'用于锚点/可靠性诊断，覆盖率与误差一起报。'),
      'C2':('pause_current_small_hole_fill','三组面积/半径/颜色参数，覆盖增量小，新增区域常错误较大。',['stereo-001'],'暂停当前局部小洞填充；不靠填满图宣称准确。'),
      'C3':('pause_current_selector','两个一致性替换阈值，PianoL获益而其他场景受损，选择未稳定。',['stereo-001'],'暂停当前BM/SGBM替换规则。'),
      'C4':('retain_hole_completion_course_fit_pending','固定规则15组同100%覆盖胜最近邻15/15、同行填充13/15；仅补洞保留原有效答案；主动替换额外10组共同区变差。',['stereo-001','stereo-002'],'保留仅补洞技术储备；双目额外输入不能算NYU单目提升，若替代Part3主线须向老师确认。')}
    reg=json.loads((OUT/'registry.json').read_text(encoding='utf-8'))
    for key,(status,decision,attempts,next_action) in decisions.items():
        reg['directions'][key]={'status':status,'decision':decision,'attempts':[{'name':n,'status':json.loads((OUT/n/'run.json').read_text())['status'],'metadata':n+'/run.json','results':n+'/result.json' if (OUT/n/'result.json').exists() else None} for n in attempts],
            'next_action':next_action,'exploratory_only':True}
    reg.update(updated_utc=stamp(),status='completed_screening_all_14',final_method_selected=False,test_accessed=False,report='../../'+REPORT,audit='audit.json')
    dump(OUT/'registry.json',reg)
    # Complete checks on early snapshots, whose manifest predates source_snapshot_sha256.
    audit=json.loads((OUT/'audit.json').read_text())
    for name in ['calibration-001','gpu-001','local-001']:
        meta=json.loads((OUT/name/'run.json').read_text());snapshot=OUT/name/'source_snapshot'
        for path,expected in meta['code_sha256'].items():assert sha(snapshot/Path(path).name)==expected,(name,path)
        audit['source_snapshot_file_counts'][name]=len(list(snapshot.glob('*.py')))
    audit['checks']['early_snapshot_code_hashes_match_original_run_metadata']=True
    dump(OUT/'audit.json',audit)
    assets=ROOT/'sources/web-evidence/2026-11-10-part3-pilot-assets.md'
    assets.write_text('''# Part3本轮小试新增资产与固定版本

日期：2026-11-10。用途：development探索，不覆盖教师PDF。原数据/权重不上传团队仓库。

## Depth Anything V2 Small
- 官方源码：https://github.com/DepthAnything/Depth-Anything-V2
- 固定commit：a561b849ebae10a6f5ef49e26c83cbbcd36c71bf；本轮只取推理所需源码。
- 官方权重：https://huggingface.co/depth-anything/Depth-Anything-V2-Small
- 固定revision：03876f8651c73a60fe4c2c48294e09fcb6838fcf。
- 文件：depth_anything_v2_vits.pth，99,218,434 bytes。
- SHA-256：715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378，与HF LFS及组员downloader记录一致。
- 本地：sources/repositories/depth-anything-v2-pilot/；sources/checkpoints/depth-anything-v2-small-pilot/。
- 原始登记：[dav2-assets.json](../../outputs/part3/pilots-20261110/dav2-assets.json)。官方infer_image，FP32、input518；没有训练或用GT拟合单张相对模型尺度。

## Middlebury官方quarter训练数据
- 页面：https://vision.middlebury.edu/stereo/eval3/
- 输入：https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-Q.zip
- GT：https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-Q.zip
- 输入ZIP：30,937,533 bytes；SHA-256 a1411f283b523541e0d2e8b3a1dd6618974a0e539aea0122490791a041fffc09。
- GT ZIP：13,555,667 bytes；SHA-256 489b6a4015951a3c865aa54c0f37dcb648b5d0efad8019264e22499cef35ca45。
- 预期哈希来源是组员固定版本downloader，不冒充独立官方数字签名。下载后整档SHA及ZIP CRC通过。
- 首次默认请求403；正常User-Agent/Referer及Range请求成功。失败和第二次日志保留，不换成非官方镜像。
- 初次只提取5组；C1/C4补验从同一已校验档案提取其余10组，不再次下载。
- 只取白名单文件，未使用不受约束的extractall。本地sources/datasets/middlebury-pilot/。
- 原始登记：[stereo-assets.json](../../outputs/part3/pilots-20261110/stereo-assets.json)；15组逐文件哈希：[inputs.json](../../outputs/part3/pilots-20261110/stereo-002/inputs.json)。

## 组员代码复用
- 上游组仓库：https://github.com/gnosis-silver/aiaa3201-project3-final
- 复用part1_stereo.py的build_matcher参数和common.py的校准/PFM读取，原仓库只读。
- 本轮GitHub只读工具对私有ref返回404；不据此推断邀请或权限被撤销。此次结果以本地固定源码及快照为依据，没有声称核查了最新remote内容。
- 原源码快照和哈希见stereo-001/source_snapshot/；stereo-002/dependency_snapshot/补记相同依赖，字节与首run快照一致。
- 组员原raw未验收，本轮是独立复跑，不冒充复现其全部原始运行过程。
''',encoding='utf-8')
    plan=ROOT/'outputs'/PLAN;text=plan.read_text(encoding='utf-8')
    if '## 7. 本轮执行收口' not in text:
        text+=f'''
## 7. 本轮执行收口

本轮14方向全部实际尝试并收口；正式判断见[探索小试结果与去留判断]({REPORT})。总账、事件和audit均已补齐。

- A2粗网格不足，补细指数、连续分段、4096像素/图；B1补更少特征与正则。
- A3/A5补彩色引导、翻转分数与扩展64图；B2小集方向矛盾，固定配方补查795图，不继续调参。
- C类无组员raw时，独立复跑官方5组；C4有信号后扩大15组，并加入最近邻/同行简单补洞同覆盖对照。C1分数并列改用期望误差，避免扫描顺序偏差。以上是为回答具体疑问而补试。
- video-001因类型错误失败，修正float32后video-002成功；不当成算法失败。
- 12项原evaluator测试及合成/分组/哈希检查通过。795原预测不变，test未跑；全部计算已结束。

下一阶段由双方讨论最终主线、课程适配与必要的最终验证；本计划不自动扩为无限实验或新训练任务。初始23:50查看点前，正式结果及全部14项运行证据已就绪。
'''
        text=text.replace('当前：已建立计划，准备进行输入/资源核对、保存名单与运行登记。C类先核对现有组员资产是否满足触发条件；没有原始输入时标记条件未满足，不当作实验负结果。','当前：已完成14方向探索和补试，见第7节与正式结果报告。下文保留最初计划和执行中调整依据。')
        plan.write_text(text,encoding='utf-8')
    catalog=ROOT/'outputs'/CATALOG;text=catalog.read_text(encoding='utf-8')
    text=text.replace('本轮只完成分析和文档整理，没有运行下面的小试。','该句描述方向册建立时的状态；用户随后已授权执行，14项的小试与补试已完成，实际结果以[小试结果与去留判断]('+REPORT+')为准。')
    catalog.write_text(text,encoding='utf-8')
    latest=f'''2026-11-10 LATEST, authorized Part3 exploration completed: all 14 catalog directions have actual attempts. Start with [正式小试结果](outputs/{REPORT}) and [执行计划与登记](outputs/{PLAN}). Results are exploratory development evidence, not final test/significance or an agreed final method. Keep A1/A2 calibration with far-range trade-offs, A6 application, A3/C1 diagnostics; A5 is weak support. Pause current A4/B1/B2/B3/C2/C3 recipes; B4 demo is not priority. C4 holes-only stereo-anchored DAv2 beats elementary equal-coverage filling on15 trainQ scenes, but has extra stereo input and cannot substitute for NYU RGB-only evaluation; confirm teacher acceptance if proposed as main Part3. B2/A4/A5 expanded to795 after mixed local checks; C4 expanded5-to15 with simple filling controls. Runtime/source snapshots, ledger/events, finite JSON, 12 evaluator tests and synthetic checks are saved under outputs/part3/pilots-20261110/. Original795 prediction SHA unchanged; ID451 retained; no test654 row inference/access, training, remote mutation, external message or paid/shared compute. All runs stopped, one implementation failure retained and corrected in a separate run. Final method, team roles and final test freeze remain to be agreed.\n\n'''
    for filename,heading in [('TASK_STATE.md','## Current Snapshot'),('SESSION_HANDOFF.md','## Current snapshot')]:
        path=ROOT/filename;text=path.read_text(encoding='utf-8');start=text.index(heading)+len(heading)
        text=text[:start]+chr(10)*2+latest+'### Previous direction-catalog checkpoint (history)'+text[start:]
        if filename=='TASK_STATE.md':
            text=re.sub(r'^- Status:.*$', '- Status: All14 exploratory pilot directions attempted with documented follow-ups and keep/pause decisions. Test deferred; final method unselected.',text,count=1,flags=re.M)
        path.write_text(text,encoding='utf-8')
    path=ROOT/'PROJECT_CHARTER.md';text=path.read_text(encoding='utf-8');text=text.replace('当前未启动这些小试，也未选定最终方法。','用户随后已授权并完成14方向探索与补试，结果见[正式小试报告](outputs/'+REPORT+')，具体执行见[计划与登记](outputs/'+PLAN+')。最终主方法仍未共同选定。')
    path.write_text(text,encoding='utf-8')
    path=ROOT/'sources/SOURCE_REGISTER.md';text=path.read_text(encoding='utf-8');text=text.replace('## 用户提供的辅助材料','本轮小试新增资产与固定版本见[资产来源登记](web-evidence/2026-11-10-part3-pilot-assets.md)：DAv2 Small源码/权重与Middlebury trainQ官方档案，含版本、校验、复用来源和范围。\n\n## 用户提供的辅助材料',1);path.write_text(text,encoding='utf-8')
    report=ROOT/'outputs'/REPORT;copy=ROOT.parent/'temp/aiaa3201-project-2026-current-response.md'
    def fix_link(match):
        target=match.group(2)
        if '://' in target or target.startswith('#'):return match.group(0)
        full=(report.parent/target).resolve();rel=os.path.relpath(full,copy.parent).replace('\\','/')
        return '['+match.group(1)+']('+rel+')'
    body=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',fix_link,report.read_text(encoding='utf-8'))
    copy.write_text('阅读副本；永久正式文件：[小试结果报告](../aiaa3201-project-2026/outputs/'+REPORT+')。'+chr(10)*2+body,encoding='utf-8')
    event('screening_closed',directions=14,report=REPORT,decisions={k:v[0] for k,v in decisions.items()})
    print(json.dumps({'registered_directions':len(decisions),'report':str(report),'plan':str(plan),'reading_copy':str(copy),'utc':stamp()},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
