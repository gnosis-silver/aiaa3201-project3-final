"""Synchronize active entrypoints after completed frozen evaluation."""
from pathlib import Path
import nyu_evaluation as e

ROOT=e.ROOT
REPORT='outputs/Project3_Part2与已有Part3收尾核查_含654正式Test_2026-11-14.md'
MASTER='outputs/Project3_Pre内容总登记_Part2与Part3完整研究脉络_2026-11-13.md'
BASE='outputs/part2/part2a_nyu/test-frozen-20261114-001'


def main():
    result=e.read(ROOT/BASE/'RESULTS.json')
    state=e.read(ROOT/BASE/'STATE.json')
    qa=e.read(ROOT/BASE/'QA.json')
    assert result['status']=='completed' and qa['status']=='passed'
    snapshot=f'''**2026-11-14本轮实质收尾已完成：[Part2与已有Part3收尾核查]({REPORT})；完整主文仍为[Pre内容总登记]({MASTER})。** 用户明确要求补齐test、交叉审计再更新主文；本轮已执行，不沿用旧“全部test暂缓”。

- Part2A：固定UniDepthV2 ViT-S/14在官方**654/654 test、0失败、0排除**；AbsRel **0.114548042**、RMSE **0.398892932m**、δ1 **0.892235023**。795 development及难例保持原阶段。
- Part3固定校正：首读前预指定**strict003**为主方法；baseline/004/共同双系数/未收缩逐图/strict003五项同654，完整保留。主方法AbsRel **0.096625247**、RMSE **0.375316819m**、δ1 **0.911596875**；对原448好/206差，对004415好/239差。不按未收缩版test均值略低而换主方法，不声称风险全面优于004。
- 效率：真实development图预热5次，GPU同步官方infer均值**33.417ms/图**、allocated峰值**484.958MiB**、reserved602MiB。源/输出480×640，内部输入实测490×644；主方法CPU特征/校正31.124ms另计，非端到端实时FPS。
- 两个原生子会话完成Part2/Part3及driver/结果复审；root独立重算baseline+primary共1308方法-图像三指标，最大差3.49e-14；五项CSV、全部ID/数组/hash通过。原保护清单94份科学文件不变。[结果]({BASE}/RESULTS.json)、[冻结]({BASE}/FROZEN_PLAN.json)、[QA]({BASE}/QA.json)。
- Part2B70帧同源对照与原人工观看已收尾，无深度GT，不欠NYU式test。新Part3融合视频**仍未由用户正常播放验收**，只能讲已有程序代理/反例，不能称已解决可见闪烁。应用/双目/结构/联合的窄结论已核查，不等于所有未来研究结束。
- 分工记录：组员Part1约2分钟；用户Part2约2分钟＋现有/不完整Part3及后续约1分钟。先全面完整连贯叙事，再压时；本轮未制作PPT/讲稿/新视频、未训练基础网络、未推仓库/外发/提交。
- 行政要求不变：全组≤5分钟MP4，11/17公告12:00与assignment13:00并存，按中午12:00前准备；最终12/11 23:59。下文带日期旧快照及“全部test暂缓”保留为历史，不能当成当前执行状态。

'''
    path=ROOT/'TASK_STATE.md'
    text=path.read_text(encoding='utf-8')
    start=text.index('**2026-11-14 17:21')
    end=text.index('**2026-11-14 正式提交页',start)
    text=text[:start]+snapshot+text[end:]
    text=text.replace('- Status: Nov14 substantive closure authorized. Part2/Part3 independent audits and development driver checks completed; new evaluator undergoing final pre-test validation. Official 654 test is required this round. No slides, upload or submission.',
                      '- Status: Nov14 substantive closure completed. All 654 test images evaluated for frozen baseline plus four fixed calibration versions; independent audits and full arithmetic QA passed. Complete Pre research register updated; no PPT, upload or submission.')
    start=text.index('## Next Recommended Actions')
    end=text.index('## P3 current focus',start)
    text=text[:start]+f'''## Next Recommended Actions

0. 先读[实质收尾核查]({REPORT})，再用[完整Pre总登记]({MASTER})第16节选内容、第17节取素材。保持2/2/1粗分工，先完整再压时，本轮没有制作PPT/演讲稿。
1. Part2A正式654与本轮主方法评价、效率和完整QA已完成，不重复启动旧test-lock/旧driver，也不重新跑已完成development或搜索。新批次先用FROZEN_PLAN/RESULTS/QA核对，原科学run不覆盖。
2. Part2B已完成；新Part3视频仍待独立人眼验收，仅当要主张可见收益时补看。组员DAv2速度/完整环境记录若要严谨附录再补，不以此阻塞现有定性结论。
3. 当前科学版本仍见11/12 CURRENT_METHODS，正式评价另外由本轮freeze绑定。任何未来研究按第15节具体问题另起；已见test不能重新用于独立选型/调参确认。GT/mask/ID451权重保持。
4. 按11/17中午12:00前准备全组≤5分钟MP4，assignment13:00冲突待统一；具体播放场次/discussant待通知。准备3—5个实质问题及追问，官方最低一问。
5. 本轮结果/总登记仅本地，未推仓库或外发。会前旧MD+ZIP仍在原分支，不把它们误当已包含本次test。最终报告/展示选材和提交另做。

'''+text[end:]
    path.write_text(text,encoding='utf-8')
    path=ROOT/'SESSION_HANDOFF.md'
    text=path.read_text(encoding='utf-8')
    start=text.index('**2026-11-14 17:21')
    end=text.index('**2026-11-14本项目独立核实',start)
    text=text[:start]+snapshot+'以下是旧轮次交接，保留历史；本次实质收尾以上段及新输出为准。\n\n'+text[end:]
    path.write_text(text,encoding='utf-8')
    for filename in ['PROJECT_CHARTER.md','OVERVIEW.md']:
        path=ROOT/filename
        text=path.read_text(encoding='utf-8')
        header,rest=text.split('\n',1)
        text=header+'\n\n'+snapshot+'以下11/14较早行政轮和11/13、11/12说明为有日期的历史，技术结果/开发来源仍有用；旧test暂缓状态已由上段接续。\n'+rest
        if filename=='PROJECT_CHARTER.md':
            text=text.replace('All NYU test including baseline remains deferred.', 'The Nov14 frozen baseline/four-calibration 654 test batch is completed; see the latest snapshot above. Earlier development history remains unchanged.')
        else:
            text=text.replace('NYUv2 test remains intentionally deferred, and the internal test-lock must support baseline-only evaluation before it is run.',
                              'The Nov14 frozen 654 test batch is now complete for the baseline and four prespecified calibration versions; the older test-lock implementation is retained as history and is not the current execution entrypoint.')
        path.write_text(text,encoding='utf-8')

    path=ROOT/'outputs/part2/manifests/part2a_run_manifest.json'
    manifest=e.read(path)
    manifest['historical_notes_before_20261114']=manifest['notes']
    manifest['notes']=['Development 795 completed Nov4; formal 654 baseline and four prespecified calibrations completed Nov14.',
                       'Current formal evaluation is a new frozen resumable driver; old code and run records remain unchanged.',
                       'strict003 was primary before first test access; no selection or refit using test; later research must disclose known test feedback.',
                       'AI policy is registered when the current instructor publishes it; do not apply old-semester policies.']
    manifest.update(status='development_and_frozen_formal_test_completed',test_evaluation_run=True,test_evaluation_status='passed',
                    test_locked_at=e.read(ROOT/BASE/'FROZEN_PLAN.json')['frozen_at_utc'],test_evaluation_started_at=state['first_test_rgb_at'],
                    test_evaluation_completed_at=result['completed_at'],test_evaluation_output_path=BASE,test_lock_scope='baseline plus four prespecified calibration versions; no claim of teammate final approval',
                    test_lock_path=BASE+'/FROZEN_PLAN.json',test_lock_sha256=result['plan_sha256'],test_result_path=BASE+'/RESULTS.json',
                    test_result_sha256=e.sha(ROOT/BASE/'RESULTS.json'),test_evaluation_qa_path=BASE+'/QA.json',test_result_summary=result['summaries']['baseline'],
                    pause_reason=None,failure_reason=None,command='tools/closure_20261114/nyu_evaluation.py: freeze, infer, score; independent verify_results.py',
                    old_tool_policy='tools/part2 old lock/runner are preserved; do not resume completed scientific computation from historical instructions')
    e.write(path,manifest)

    path=ROOT/'tools/part2/README.md'
    text=path.read_text(encoding='utf-8')
    text=text.replace('# Project 3 Part 2 execution tools',f'''# Project 3 Part 2 execution tools

## Current closure — 2026-11-14

Part2A formal 654/654 and Part2B's validated 70-frame comparison are complete.
Use [`../closure_20261114/README.md`](../closure_20261114/README.md) for the fixed
evaluation evidence and read-only validation. The old lock/runner below remain
historical tools, not instructions to repeat completed evaluation. Full Chinese
closure: [`../../{REPORT}`](../../{REPORT}).''',1)
    text=text.replace('inspection. The UniDepth runner currently enables development inference only;\ntest execution is explicitly disabled until the real development smoke succeeds\nand the evaluator, checkpoint, input configuration and test lock are verified.',
                      'inspection. The original initial-checkpoint instructions kept test disabled\nuntil development and the protocol passed. Those prerequisites are complete;\nthe Nov14 frozen formal evaluation uses the independent closure_20261114 entrypoint.')
    text=text.replace("and is accepted under the instructor clarification. The teammate's DAv2 results\nare still required for the final Part 2B side-by-side comparison. No DAv2\npredictions are generated or claimed by these tools.",
                      'and is accepted under the instructor clarification. The teammate supplied DAv2\non Nov9; the same-source/frame validation, side-by-side comparison, and user\nqualitative review are complete. These tools do not create his original DAv2 predictions.')
    text=text.replace('When the teammate supplies the Part 1B DAv2 result, validate it before making\nany visual comparison.',
                      'The supplied Part1B DAv2 result has already passed this validation.\nThe following documents the reusable handoff procedure for later inputs.')
    path.write_text(text,encoding='utf-8')
    path=ROOT/'outputs/AIAA3201_PROJECT3_PART2_EXECUTION_RUNBOOK_2026-11-03.md'
    # Preserve dated steps as history; put an unambiguous current authority ahead.
    backup=ROOT/'notes/closure-audit-20261114/before-current-update/outputs'/path.name
    backup.write_bytes(path.read_bytes())
    text=path.read_text(encoding='utf-8')
    first,rest=text.split('\n',1)
    new=f'''\n\n> **11/14当前状态：Part2实质收尾已完成。** 正式654/654、0失败；Part2B同源70帧对照与人工观察已完成。当前说明见[收尾核查]({Path(REPORT).name})；完整叙事见[Pre总登记]({Path(MASTER).name})。原795开发和所有旧科学结果保留。本文件下方带日期步骤（含旧Step6/7/9、test-lock、等组员和四分钟安排）是历史过程，不再作为待执行清单；不要据旧段重跑或索要开工批准。正式评价由新冻结工具完成，证据见part2/part2a_nyu/test-frozen-20261114-001/。全组现上限5分钟；组内2/2/1仅粗分配，先完整叙事后压缩。\n\n'''
    path.write_text(first+new+rest,encoding='utf-8')
    print('Current state, four entrypoints, Part2 manifest, README and runbook synchronized.',flush=True)


if __name__=='__main__':
    main()
