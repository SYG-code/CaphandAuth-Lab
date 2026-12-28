# CaphandAuth Lab · 电容屏手掌认证

手掌在电容屏上滑过时，传感器可以连续记录多帧灰度图。CaphandAuth 将同一次滑动的图像跟踪、对齐并聚合，再提取特征，为每位注册用户训练单分类器。这个仓库整理了原项目的 Python 实验流程，作为后续工程改进的起点。

原研究由 Xiaojing Zhu 等发表于 ACM SenSys 2025。实验设计和论文中的性能数据属于原团队。本仓库的后续工程贡献可通过各成员的 Issue、提交和合并记录追溯。[原论文](https://doi.org/10.1145/3715014.3722046)

## 源码范围

| 文件 | 在流程中的作用 |
| --- | --- |
| `pipeline.py` | 读取滑动序列，执行注册与认证实验，记录各阶段耗时 |
| [Utils/FrameInput.py](Utils/FrameInput.py)、[Utils/CapImgCSV.py](Utils/CapImgCSV.py) | 读取灰度图序列和电容矩阵 CSV，返回有序二维灰度帧 |
| `Utils/Dataset.py` | 将内存灰度帧和磁盘图像目录封装为 PyTorch 数据集 |
| `Utils/SuperResolution.py`、`Utils/WeakAlign/` | 检测、跟踪、对齐和多帧聚合 |
| `Utils/FeatureExtraction.py` | 图像尺寸调整、训练与验证变换、批量特征提取 |
| `Utils/OCC.py`、`Utils/ParameterSelection.py` | 单类 SVM、变分自编码器、交叉验证及认证阈值选择 |
| `caphandauth/` | 保存、加载和验证可重复使用的单类 SVM 用户档案 |

首次导入的九个 Python 文件取自原项目工作副本的 `CaphandAuth_pipeline`。原目录旁另有独立的超分辨率开发库 `SuperResolution` 与训练实验库 `timm`，两者各自保存有 Git 历史。这里以已整合的认证流程作为开发基线。

## 采集工具、数据与第三方代码

| 资源 | 使用方式 | 上游许可 |
| --- | --- | --- |
| [QueueRear/CapImg](https://github.com/QueueRear/CapImg) | 配套 Android 采集工具。需要采集端时到原仓库获取 | [GNU GPL v2](https://github.com/QueueRear/CapImg/blob/fc1256f28ce5216096ba48477036cef3110e6ffc/LICENSE) |
| [QueueRear/CaphandAuth_Dataset](https://github.com/QueueRear/CaphandAuth_Dataset) | 原研究的数据集及子集定义。复现实验时记录用到的上游版本、子集及其与本地目录的对应关系 | [Apache-2.0](https://github.com/QueueRear/CaphandAuth_Dataset/blob/40a010553637186a1ffc9c6b8b7f39b62002a44f/LICENSE) |
| [WeakAlign](https://github.com/ignacio-rocco/weakalign) | `Utils/WeakAlign/` 中的几何匹配和变换实现沿用了该项目的代码。上游另行提供预训练模型 | [MIT 版权与许可声明](third_party/WeakAlign-LICENSE.txt) |

WeakAlign 对应的研究为 I. Rocco、R. Arandjelović、J. Sivic 的 *End-to-end weakly-supervised semantic alignment*。仓库中的许可副本保留了 Ignacio Rocco 的版权声明。[论文](https://arxiv.org/abs/1712.06861) · [上游许可证原文](https://github.com/ignacio-rocco/weakalign/blob/52505eaeed52dc82cf755919b119ef99fe8b1ed1/LICENSE)

## 本地预览输入帧

在仓库根目录使用带 Tkinter 的 Python 3.9 或更新版本运行：

```sh
python -m pip install numpy "Pillow>=9.1"
python -m app
```

窗口默认显示合成的移动灰度光斑。点击“运行 CPU 演示”，在“输入帧”“裁剪帧”“聚合帧”间切换，对照同一帧位置的结果。演示无需 GPU、网络或模型权重。固定中心裁剪替代检测与跟踪，跳过帧间对齐，用灰度均值模拟聚合。每个位置从当前帧起最多取四帧，末尾按剩余帧数求均值。界面会标明这些测试替身，演示止于聚合图。

点击“选择图像目录…”打开一次滑动的图像序列。窗口先显示输入帧，再检查帧质量和模型文件。用“上一帧”和“下一帧”查看各帧的灰度范围。恒定帧的所有像素灰度相同，相邻重复帧与上一帧逐像素相同。两种标记可以同时出现，所有帧都保留原顺序。点击“合成示例”可切回示例。目录格式见[输入说明](docs/data-input.md)。

点击“模型详情”查看有问题的文件路径，包括缺失文件、空文件和 Git LFS 指针。预检复用认证阶段的文件检查，另查帧间对齐所需的 ResNet101 默认缓存，支持 `TORCH_HOME` 和 `XDG_CACHE_HOME`。缺少权重时仍可翻帧。本地预览只检查文件，不下载权重、不加载推理模型，也不生成认证分数或判定。预检通过后仍需在真实推理时验证权重兼容性。

在桌面环境运行 `python -m unittest discover -s tests/app_preview -v` 检查预览功能。

## 导入一次滑动的灰度帧

仅导入数据需要 NumPy 和 Pillow。图像目录按文件名自然排序，CSV 按原始记录顺序读取。CSV 的 `shape` 参数按 **(宽, 高)** 传入，每帧返回 **(高, 宽)** 的二维 `uint8` 数组。

```python
from Utils.FrameInput import load_frames

images = load_frames("data/swipe_01/")
frames = load_frames("data/recording.csv", shape=(37, 49))
```

[输入格式与三帧示例](docs/data-input.md) 说明支持的后缀、`Matrix` 字段格式、归一化与错误处理。运行 `python -m unittest discover -s tests -v` 可用合成数据检查导入功能。缺少推理依赖时会跳过流水线兼容性测试。

## 运行前准备

### 模型文件

本仓库通过 Git LFS 提供下表前四个模型文件。安装 Git LFS 后，在仓库根目录运行 `git lfs pull` 下载权重，再运行 `git lfs fsck` 检查完整性。默认路径以仓库所在位置为准，可从任意工作目录运行[资源预检与认证接口](docs/auth-results.md)。

| 默认文件路径 | 用途 | 加载位置 |
| --- | --- | --- |
| `Models/yolov8.onnx` | 手掌检测 | [YOLOv8](Utils/SuperResolution.py) |
| `Models/nanotrack_backbone_sim.onnx` | NanoTrack 特征提取 | [Track](Utils/SuperResolution.py) |
| `Models/nanotrack_head_sim.onnx` | NanoTrack 跟踪预测 | [Track](Utils/SuperResolution.py) |
| `Models/weakalign_resnet101_affine_tps.pth.tar` | 帧间对齐 | [WeakAlign](Utils/WeakAlign/WeakAlign.py) |
| `Models/feature_swin.pth` 或 `--feature-model` 指定的文件 | 注册和认证时提取特征 | [register、authentication](pipeline.py) |

WeakAlign 初始化时还会请求 torchvision 的 ResNet101 预训练权重，离线环境需提前准备缓存。

**当前缺口**：本仓库和已核对的原项目快照都未包含 `feature_swin.pth`。请向原团队索取与聚合图像对应的已训练模型。原项目的 `timm/src/pretrain.py` 和 `timm/cfg/pretrain.yaml` 提供训练线索，尚未验证能否复现该权重。

### 数据目录

使用[公开数据集](https://github.com/QueueRear/CaphandAuth_Dataset/tree/main/dataset)时无需安装 CapImg。下表以仓库下的 `dataset/` 为默认根目录。尖括号表示实际目录名。

| 用途 | 代码读取的相对目录 | 公开数据与准备要求 |
| --- | --- | --- |
| 注册 | `Authentication/train/raw/<ID>/<滑动类型>/` | 保留 Dataset-1 的编号和滑动类型目录 |
| 认证 | `Authentication/test/raw/<ID>/control/<序列>/` | 基准测试可参考 Dataset-2a，在编号和时间戳序列间补一层 `control/` |
| 阈值选择 | `public/agg/` | 准备聚合负样本。Dataset-0-star 的用途相符，但尚未核实其预处理与原实验一致 |

[pipeline.py](pipeline.py) 只选取 `d_q_c_di`、`d_q_c_ver`、`d_q_s_su`、`d_s_c_su`、`d_s_s_di`、`d_s_s_ver` 六类注册序列。认证时从 `control/` 随机选取一个序列。序列内图像按文件名自然排序，同一序列的帧尺寸需一致。[ParameterSelection.py](Utils/ParameterSelection.py) 单独读取负样本。

默认入口先访问预热编号 `61`，再遍历 `0–59`。公开的 Dataset-1 和 Dataset-2a 仅含 `0–59`，可用 `--users 0 1` 等参数指定实际准备好的用户。

## 跟踪与聚合

调用 `super_resolution(frames, paths=PipelinePaths(model_dir="Models"))` 可指定模型目录，`PipelinePaths` 从 `Utils.Resources` 导入。输入是按顺序排列的灰度帧。跟踪失败或完全越界的帧会被跳过，部分越界的框会裁剪到图像边界。如果没有有效的裁剪结果，程序会抛出 `ValueError`。

检测未达到置信度阈值、初始检测框无效或跟踪器初始化明确失败时，流程不会继续跟踪，并会抛出 `ValueError`。部分越界的初始框会先裁剪到图像范围。

使用 `python -m unittest discover -s tests -v` 可运行合成图像与模拟跟踪测试，需要 NumPy、OpenCV 和 PyTorch，不需要模型权重。

### 多帧重建的输入和输出

原始帧应与 `load_frames` 的输出一致，均为同尺寸、非空的二维 `uint8` 灰度图。错误信息中的帧号从 0 开始。跟踪后允许裁剪结果大小不同，聚合时会将它们居中补零到相同尺寸。

直接调用 `Aggregate` 时，放大倍数和滑动窗口长度都应为正整数。种子帧默认取中间帧，也可以使用有效的正负索引。`img_align()` 返回放大后的种子帧区域，类型为 `float32`。`aligned_dataset(num)` 为每个有效帧返回一张补齐尺寸的 `uint8` 图像，从当前帧开始对最多 `num` 帧求平均。末尾不足一窗时按实际帧数计算。

运行 `python -m unittest discover -s tests -p test_reconstruction.py -v` 可单独检查重建像素、模型路径和异常输入。

## 如何检查基线

在仓库根目录使用 Python 3.9 或更新版本执行以下命令。无需先准备数据和权重。

```sh
python -m compileall -q pipeline.py Utils
```

退出码为 0 且没有错误输出表示语法检查通过。该命令会生成本地字节码缓存，不会导入运行依赖、读取样本或加载权重。完整推理还需验证依赖兼容性、资源可读性及注册和认证流程。

**运行环境**。代码导入 PyTorch、torchvision、OpenCV（含 TrackerNano）、NumPy、pandas、SciPy、scikit-learn、Pillow 和 Matplotlib。原有子项目使用过不同环境，当前基线尚无经端到端验证的依赖组合。

`register()` 和 `authentication()` 保留原有计时返回值。需要分类器、阈值和逐帧判定时，使用 [register_result() 和 authentication_result()](docs/auth-results.md)。两种分类器都按分数大于或等于阈值判为通过。

## 本地用户档案

已有兼容的特征向量时，可通过[注册档案命令](caphandauth/README.md)注册用户、保存模型、在重启后验证新特征并撤销档案。该入口处理特征向量，原始图像仍需先经过对应的检测、对齐与特征提取流程；当前缺失的 `feature_swin.pth` 不会由档案模块替代。

注册后可使用独立的本人/非本人验证向量[校准档案阈值](caphandauth/README.md)，查看所提供样本中的误受与误拒比例。观测结果不代表真实部署环境的认证准确率。

一次滑动产生多帧特征时，可用[整次滑动验证命令](caphandauth/README.md)得到一个通过或拒绝结果，并通过退出码接入其他程序。

不预先提供用户 ID 时，可用[手掌滑动查找命令](caphandauth/README.md)对已注册档案进行 1:N 检查；只有唯一档案通过才返回匹配身份。

同一命令还提供[采集数据检查与 PNG 导出](caphandauth/README.md)，可直接处理 CapImg 矩阵 CSV 或灰度图目录，标出恒定和重复帧并保留原始帧号；这一步不需要模型权重。

## 查看实验耗时

浏览器打开[实验耗时查看器](tools/timing-explorer/index.html)，可导入 `pipeline.py` 输出的 CSV，对比多份记录的注册与逐帧认证耗时。工具离线运行，支持示例数据和汇总导出；字段说明见[工具文档](tools/timing-explorer/README.md)。

## 许可与参与

当前为私有协作基线。认证流程的公开范围、原作者署名和顶层许可证待权利人确认。上表的许可适用于各自标明的材料。正式发布时应据确认结果补齐本节及顶层许可文件。

参与改进请阅读[贡献指南](CONTRIBUTING.md)。
