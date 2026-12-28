# Windows 手掌认证软件

适用于 64 位 Windows（x64）。解压整个 `CaphandAuth-Windows-x64.zip`，打开解压后的 `CaphandAuth` 文件夹，双击 `CaphandAuth.exe`。请把 EXE 与同文件夹内的 `_internal` 一起保留。电脑无须安装 Python。

1. 在「注册手掌」输入档案名称与特征来源，选择一份至少有两行的本人特征 CSV，点击「创建档案」。
2. 在「验证滑动」选中档案，选择另一次滑动的特征 CSV，点击「验证这次滑动」。窗口显示整次结果与通过的帧数。最低帧数和通过比例可调整，默认值是起步参数，实际使用前需要用代表性滑动数据确认。
3. 在「档案管理」查看目录或删除档案。默认保存在 `%LOCALAPPDATA%\CaphandAuth\profiles`，重新打开软件仍可使用。若已有命令行创建的档案，可在当前会话切换到对应文件夹。

特征 CSV 为 UTF-8 编码的纯数字文件，无表头，一行一帧，支持逗号或分号分隔。注册与验证使用同一特征提取器和预处理。原始 CapImg 文件和手掌图片需要原项目的 `feature_swin.pth` 完成特征提取，再导入软件。档案会保存在本机的所选目录内。

## 从源码构建

在 Windows x64 的仓库根目录使用带 Tcl/Tk 的 64 位 Python 3.12 执行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-desktop-build.txt
.\.venv\Scripts\python.exe tools\windows\build.py
```

构建输出为 `dist\CaphandAuth-Windows-x64.zip`。源码调试可用 `python -m caphandauth.desktop` 启动窗口。
