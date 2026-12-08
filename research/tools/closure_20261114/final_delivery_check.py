"""Final local documentation and publication audit; no scientific computation."""
from pathlib import Path
import re
import json
from urllib.parse import unquote
import hashlib
import nyu_evaluation as e

ROOT=e.ROOT
master=ROOT/'outputs/Project3_Pre内容总登记_Part2与Part3完整研究脉络_2026-11-13.md'
report=ROOT/'outputs/Project3_Part2与已有Part3收尾核查_含654正式Test_2026-11-14.md'
current=ROOT.parent/'temp/aiaa3201-project-2026-current-response.md'
archive=ROOT/'notes/discussionachieve/20261114-part2-part3-substantive-closure-and-test.md'
out=e.DEFAULT_OUT


def links(path):
    text=path.read_text(encoding='utf-8-sig')
    refs=re.findall(r'^\[[^\]]+\]:\s*(\S+)',text,re.M)
    inline=re.findall(r'\]\(([^\)]+)\)',text)
    checked=[]
    for dest in refs+inline:
        if dest.startswith(('http:','https:','mailto:','#')):
            continue
        dest=unquote(dest.strip('<>')).split('#')[0]
        target=Path(dest[1:]) if re.match(r'^/[A-Za-z]:/',dest) else path.parent/dest
        assert target.exists(),(str(path),dest)
        checked.append(dest)
    assert '\ufffd' not in text, str(path)
    return dict(file=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), local_links=len(checked), sha256=e.sha(path))


def main():
    results=e.read(out/'RESULTS.json')
    scientific=e.read(ROOT/'notes/pre-content-register-20261113/PROTECTED_SOURCES_SHA256.json')
    assert all(e.sha(ROOT/p)==digest for p,digest in scientific.items())
    assert e.sha(ROOT/'notes/formal-submission-review-20261114/Pre总登记_20261113原发布版_行政更新前.md')=='357497012f65cd0344af7887ed418ea88505d0050dceda43364a121e6d93f42e'
    oldmaster=e.read(ROOT/'notes/closure-audit-20261114/before-current-update/SHA256.json')[0]
    assert e.sha(ROOT/'notes/closure-audit-20261114/before-current-update/outputs'/master.name)==oldmaster['sha256']
    manifest=e.read(ROOT/'outputs/part2/manifests/part2a_run_manifest.json')
    assert manifest['test_evaluation_run'] is True and manifest['test_evaluation_status']=='passed'
    assert manifest['test_result_summary']==results['summaries']['baseline']
    t=master.read_text(encoding='utf-8')
    forbidden=['654 张正式 test 未跑','654 | 未运行','当前继续暂缓；本轮整理没有补跑','NYU test 仍待补','test 未确认','当前收缩均值更好']
    assert not any(s in t for s in forbidden)
    assert t.count('### 6.13 ') == 1
    assert all(f'### R{n}：' in t for n in range(1,12))
    for val in ['0.114548','0.398893','0.892235','0.096625','0.375317','0.911597']:
        assert val in t
    assert e.sha(current)==e.sha(archive)
    files=[master,report,current,archive,ROOT/'TASK_STATE.md',ROOT/'SESSION_HANDOFF.md',ROOT/'PROJECT_CHARTER.md',ROOT/'OVERVIEW.md',ROOT/'tools/part2/README.md',ROOT/'tools/closure_20261114/README.md']
    checks=[links(p) for p in files]
    plan=e.read(out/'FROZEN_PLAN.json')
    assert e.sha(out/'FROZEN_PLAN.json')==results['plan_sha256']
    assert e.sha(out/'RESULTS.json')==e.read(out/'STATE.json')['results_sha256']
    assert all(e.sha(ROOT/p)==digest for p,digest in plan['code_sha256'].items())
    audit=e.read(ROOT/'notes/closure-audit-20261114/MASTER_CHANGELOG.json')
    audit.update(final_master_sha256=e.sha(master),final_report_sha256=e.sha(report),
                 final_manual_edits=[dict(scope='master R1',reason='State the mean comparison reference explicitly: better than004, worse than unshrunk'),
                                     dict(scope='report QA paragraph',reason='Keep shell redirection behavior in internal execution record rather than user-facing explanation')])
    e.write(ROOT/'notes/closure-audit-20261114/MASTER_CHANGELOG.json',audit)
    publication=dict(status='passed',published_at=e.now(),science_files_preserved=len(scientific),
                     test_images=654,test_failures=0,plan_sha256=results['plan_sha256'],results_sha256=e.sha(out/'RESULTS.json'),
                     master_sha256=e.sha(master),report_sha256=e.sha(report),current_response_sha256=e.sha(current),
                     links_checked=sum(r['local_links'] for r in checks),files=checks,
                     old_publication_preserved=True,new_ppt=False,new_video=False,repository_push=False,external_message=False,
                     independent_part2_result_audit='PART2_FINAL_RESULT_AUDIT.md',independent_part3_narrative_audit='FINAL_NARRATIVE_AUDIT.md')
    e.write(ROOT/'notes/closure-audit-20261114/DELIVERY_CHECK.json',publication)
    print(json.dumps(publication,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
