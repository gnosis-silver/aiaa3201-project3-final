"""Export and execute an isolated two-file application runtime with fixed models."""
from core import *
import subprocess
import cv2


def main():
    selected=OUT/'models/application_continued_002.json';fixture=OUT/'application-click-examples-004/input_0623'
    folder,meta=start('application-delivery-001','application',dict(selected_model_sha256=sha(selected),
        dependencies=['numpy','opencv-python'],no_GT_decoded=True,
        export_change='CLI MODEL constant points beside script in exported runtime; all inference code otherwise copied exactly'))
    try:
        runtime=folder/'runtime';runtime.mkdir()
        source=Path(__file__).parent
        for name in ['application_render.py','application_cli.py']:shutil.copy2(source/name,runtime/name)
        cli=runtime/'application_cli.py';text=cli.read_text(encoding='utf-8')
        old="MODEL=ROOT/'outputs/part3/continuation-20261112/models/application_continued_002.json'"
        assert text.count(old)==1;text=text.replace(old,"MODEL=Path(__file__).with_name('application_continued_002.json')")
        cli.write_text(text,encoding='utf-8')
        for name in ['application_continued_002.json','application_matched_simple_control.json','application_matched_local_control.json']:
            shutil.copy2(OUT/'models'/name,runtime/name)
        dump(runtime/'application_old005_control.json',dict(config=dict(kind='old005',tau=.12,old_strength=.5),role='exact original005 control'))
        case=json.loads((fixture/'case.json').read_text(encoding='utf-8'));example=folder/'example';example.mkdir()
        for name in ['rgb.png','depth.npy','case.json']:shutil.copy2(fixture/name,example/name)
        cmd=[sys.executable,'-B',str(cli.resolve()),'--rgb','example/rgb.png','--depth','example/depth.npy',
            '--focus-point',*map(str,case['point']),'--sigma','16','--output','example/result.png']
        completed=subprocess.run(cmd,cwd=folder,capture_output=True,text=True,encoding='utf-8')
        (folder/'standalone.log').write_text(completed.stdout+completed.stderr,encoding='utf-8')
        assert completed.returncode==0,completed.stderr
        expected=np.load(fixture/'expected.npy',allow_pickle=False);actual=cv2.cvtColor(cv2.imread(str(example/'result.png')),cv2.COLOR_BGR2RGB)
        error=int(abs(actual.astype(np.int16)-np.uint8(np.clip(expected,0,1)*255).astype(np.int16)).max())
        assert error==0,'exported default CLI differs from evaluated selected renderer'
        readme=['# 点击支持的背景虚化运行包','',
            '这份包只需Python、NumPy、OpenCV。无需项目core、GT、训练代码或网络。当前版本增加点击支持的局部RGB/深度连接保护，沿用005取色；新取样与分层未采用。','',
            '从本目录运行：','',
            '    python runtime/application_cli.py --rgb example/rgb.png --depth example/depth.npy --focus-point 367 273 --sigma 16 --output my_result.png','',
            'RGB需与浮点米制深度数组尺寸相同。点击坐标为X Y。固定米制焦点用 `--focus-m 米数 --anchor X Y`。','',
            '同量全局/局部保护对照：加 `--model runtime/application_matched_simple_control.json` 或 `--model runtime/application_matched_local_control.json`；原005用 `--model runtime/application_old005_control.json`。','',
            '输出图、原图/结果对照图及PNG.json记录；拒绝覆盖。可选 `--calibration-model` 输入单调knots/values模型，对原深度应用后协调深度容差与宽度。','',
            '局部范围不是完整语义物体识别，细腿/遮挡/物体内深度变化仍可能漏保。更多保护会增加背景过保和部分边界误差；复杂支持不保证胜过所有简单对照。质量表格另见application-report-001/REPORT.md。','',
            f'隔离运行出口码0；相对固定评估输出uint8最大差异{error}。示例只导出RGB/预测深度，不含GT。','']
        (folder/'README.md').write_text('\n'.join(readme),encoding='utf-8')
        files={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file() and 'source_snapshot' not in p.parts and p.name not in ['run.json','result.json']}
        dump(folder/'FILES.json',files)
        finish(folder,meta,dict(checks=dict(standalone_exit_code=0,default_model_resolved=True,RGB_uint8_max_difference=error,no_GT_decoded=True),
            runtime_files=list(files),files_sha256=files,command=cmd))
        print(json.dumps(dict(completed=meta['name'],standalone_exit_code=0,RGB_uint8_max_difference=error)))
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
