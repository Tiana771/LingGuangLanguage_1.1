# Uni-Sign 摄像头试验

这是与主应用隔离的本机实验页。它录制一段摄像头视频，使用 E 盘的 Uni-Sign CSL-Daily pose-only 权重做句级翻译。页面仅绑定 `127.0.0.1`，上传的视频在单次请求结束后删除。

当前电脑没有 NVIDIA GPU，实验使用 CPU。首次推理会从 Uni-Sign 压缩包提取代码，并由 RTMLib 下载 COCO-WholeBody 姿态检测 ONNX 权重。

## 启动

在项目根目录打开 PowerShell：

```powershell
py -3.9 -m venv .\unisign_probe\.venv
.\unisign_probe\.venv\Scripts\python.exe -m pip install --upgrade pip
.\unisign_probe\.venv\Scripts\python.exe -m pip install torch==2.1.2+cpu torchvision==0.16.2+cpu --index-url https://download.pytorch.org/whl/cpu
.\unisign_probe\.venv\Scripts\python.exe -m pip install -r .\unisign_probe\requirements.txt
.\unisign_probe\.venv\Scripts\python.exe .\unisign_probe\server.py
```

然后在浏览器打开 `http://127.0.0.1:8765/`，允许摄像头权限，填写本轮实际做的表达，录制一段 3–6 秒的完整手语，并在动作完成后立即停止。最长录制 8 秒。结果会同时显示躯干和手部关键点覆盖帧数，便于区分姿态检测和翻译问题。首轮加载可能需要几分钟。

## 模型路径

默认读取以下文件：

- `E:\unisignCode\Uni-Sign-main.zip`
- `E:\signLanguage\wight\csl_daily_pose_only_slt.pth`
- `E:\mt5-base`

如果路径不同，可在启动服务前设置 `UNISIGN_CODE_ZIP`、`UNISIGN_CHECKPOINT` 和 `UNISIGN_MT5_DIR` 环境变量。

这次试验只用于判断该模型对当前摄像头输入和手语表达是否能生成可理解的句子。它不是单词识别测试。需要留意每次录制的内容、翻译结果、姿势检测耗时和模型推理耗时。

