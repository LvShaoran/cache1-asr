"""Package the offline review page and its exact audio assets, without model results."""
from pathlib import Path
import zipfile
from prepare import ROOT, read, save, sha

INSTRUCTIONS = '''# 两场中文会议离线审核

1. 完整解压本压缩包，保留 review.html 旁边的 audio 文件夹。
2. 用浏览器打开 review.html；无需运行本地服务或模型。
3. 先听录音、分别勾选 A/B 发音判断，再保存第一阶段查看上下文。第二阶段可选原文、写理由，并填写综合判断。
4. “保存当前进度”允许暂存未完成的条目。页面会在当前浏览器自动保存，换浏览器、换路径或清除浏览器数据可能无法恢复旧进度。
5. 请定期点击“导出JSON”，保存 idea1_meeting_review_v1.json。之后可用“导入进度JSON”恢复；完成一部分也能导出。
6. 导出的JSON需要手动交回，页面不会上传。若此前看过某条的模型结果，请如实勾选相应选项。

共1167处文字差异，来自两场会议；音频共5条轨道。默认按固定顺序显示，可以用“原序号”直接跳转。A/B不显示reference/hypothesis身份，页面不含模型分数与报警。

初始“局部录音”使用原ASR片段或已有对齐范围，并非已经确认的逐字裁剪。如果目标不清、背景声干扰或定位不准，请记录相应听感标签，允许选择“无法确定”。

无需一次审核完全部条目。若只审核模型报警项，只能评估这些报警的表现，不能据此估计全体召回率；未审核条目不会自动当作正确。

浏览器交互测试按用户要求暂停。本包已做离线数据和JavaScript静态检查，尚未完成真实浏览器播放、刷新恢复及导出再导入验收。
'''


def main():
    instructions = ROOT / '离线使用说明.md'
    instructions.write_text(INSTRUCTIONS)
    files = [ROOT / 'review.html', instructions] + [ROOT / r['path'] for r in read(ROOT / 'review_audio.json')]
    path = ROOT / 'meeting_blind_review.zip'
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for file in files:
            archive.write(file, file.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(path) as archive:
        assert set(archive.namelist()) == {file.relative_to(ROOT).as_posix() for file in files}
        assert archive.testzip() is None
    save(ROOT / 'review_bundle.json', dict(
        archive=path.name, bytes=path.stat().st_size, sha256=sha(path),
        files={file.relative_to(ROOT).as_posix():sha(file) for file in files},
        model_scores_included=False, private_mapping_included=False, automatic_upload=False,
        browser_test='PAUSED_BY_USER'))
    print(path, path.stat().st_size)


if __name__ == '__main__':
    main()
