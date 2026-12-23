# 本地用户注册档案

这个模块提供可重复使用的单类 SVM 注册和验证流程。注册时从多行特征向量训练用户模型并保存到本地；后续进程加载该档案，对每一行新特征给出分数和通过/拒绝结果。还支持列出和撤销档案。档案只包含数值参数，不使用 Python pickle 加载模型。

## 安装和输入

在仓库根目录运行：

```sh
python -m pip install -r requirements-profile.txt
```

输入 CSV **没有表头**，每行一个特征向量，每列一个有限数值。注册文件至少两行；验证文件可包含一行或多行独立尝试。两次使用的特征维度、模型和预处理必须相同。`--extractor-id` 是调用方为这一整套特征提取流程指定的固定标识；更换模型或预处理时必须更换标识。也支持 `--delimiter ';'` 读取分号分隔文件。

## 注册、验证和撤销

下面的 `enroll.csv` 和 `attempt.csv` 是用户自己提取的特征向量文件：

```sh
python -m caphandauth enroll --user alice --extractor-id my-encoder-v1 --features enroll.csv
python -m caphandauth verify --user alice --extractor-id my-encoder-v1 --features attempt.csv
python -m caphandauth list
python -m caphandauth delete --user alice
```

默认档案目录是仓库根目录下的 `profiles/`，该目录已被 Git 忽略；可以用 `--profiles` 改到别的位置。重复注册同一用户时，只有显式加 `--replace` 才会覆盖旧档案。验证命令输出 JSON，其中 `results` 对输入每一行给出 `score` 和 `accepted`，分数越高越倾向通过。退出码 0 表示命令执行成功，即使某次验证被拒绝；输入或档案错误返回 2。

默认阈值 0 是 scikit-learn 单类 SVM 的判别边界，可以通过注册时的 `--threshold` 传入自行校准的值。阈值、特征模型和采集条件共同决定实际误拒/误受情况；本模块不提供未经验证的安全性能承诺。档案保存了从生物特征导出的支持向量，默认没有加密，应放在受访问控制的本地目录，不能提交到仓库。

Python 调用方可以使用 `fit_profile`、`save_profile`、`load_profile`，也可以把现有 `register(..., 'svm')` 返回的分类器和阈值传给 `profile_from_estimator` 后保存。验证输入仍须是同一提取器生成的二维特征矩阵。

当前仓库缺少 `feature_swin.pth`，所以这个命令不能直接把 CapImg CSV 或原始手掌图像变成特征向量。原始图像到特征的流程需要可用的模型权重和正在开发的数据输入接口。

运行本模块测试：

```sh
python -m unittest discover -s tests -p 'test_*profile*.py' -v
```

## 检查与整理一次采集

`inspect-swipe` 直接读取一次 CapImg `Matrix` CSV 或一个灰度图目录，输出每帧的亮度范围、零值比例、恒定帧及与前一帧完全相同的帧号。CSV 必须显式指定矩阵的宽和高；帧号从 1 开始。这个命令只需 NumPy 和 Pillow，不加载特征模型。

```sh
python -m caphandauth inspect-swipe data/recording.csv --width 37 --height 49
python -m caphandauth inspect-swipe data/swipe_01 --export output/swipe_01
```

加 `--export` 会在**新的**输出目录里写入无损 PNG 和 `manifest.json`，保留原始帧号。目标目录已存在时命令会拒绝覆盖。只有显式加 `--drop-constant` 才会在导出时省略恒定帧；重复帧只报告，不自动删除，因为静止采集可能产生重复图像。CSV 的恒定矩阵经现有导入器转换后会成为全零帧；重复判断也基于转换后的灰度图。

这些指标仅描述采集数据本身，不能判断是否真的拍到手掌，也不能替代模型认证或证明生物识别性能。PNG 和档案仍属于可能敏感的生物特征数据，示例把导出目录放在已被 Git 忽略的 `output/` 下。
