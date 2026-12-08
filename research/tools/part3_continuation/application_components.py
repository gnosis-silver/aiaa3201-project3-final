"""Document component decisions without reading image/depth arrays."""
from core import *


def main():
    names=['application-subject-001','application-subject-002','application-subject-004','application-subject-005']
    folder,meta=start('application-components-001','application',dict(sources=names,no_new_arrays_or_GT=True))
    try:
        results={n:json.loads((OUT/n/'result.json').read_text(encoding='utf-8')) for n in names}
        text=['# 应用端组件开发与强对照','',
            '固定版本为models/application_continued_002.json：可信焦点支持的局部RGB/深度连接范围，纯opacity保护；沿用005取色。两档sigma仅explore64选择。','',
            '四轮有效开发：首轮绝对种子色/深度/连接与分层；第二轮局部颜色连续增长/保护预算/单取样；第四轮分离opacity/取色并检查两强度；第五轮焦点可信核心初始化GrabCut。subject003因零取样组件实现错误主动停止，不使用其部分数据选择。','',
            '新增范围能力能集中保护物体轮廓，但不保证全面胜过同量全局或局部高斯保护；强对照与局部背景误保须并列交代。没有语义物体GT、光学GT或用户偏好评价。','']
        for n,r in results.items():
            text += [f'## {n}','',f"选中 {r['selection']['selected']}；耗时 {r['elapsed_seconds']:.1f}秒。",'',
                '| 配置 | 声明目标变化 | 远背景虚化约束 |','|---|---:|---|']
            for c in r['selection']['comparisons']:
                text.append(f"| {c['variant']} | {c['mean_objective_change']:.8f} | {c['background_blur_guard']} |")
            text.append('')
        (folder/'COMPONENTS.md').write_text('\n'.join(text),encoding='utf-8')
        finish(folder,meta,dict(selection_by_run={n:r['selection'] for n,r in results.items()},
            selected_model='models/application_continued_002.json',model_sha256=sha(OUT/'models/application_continued_002.json')))
        print(folder)
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
