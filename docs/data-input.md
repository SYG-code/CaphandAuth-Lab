# 读取一次滑动的灰度帧

`load_frames` 每次读取一个图像目录或一个 CSV 文件，返回非空的 `list[np.ndarray]`。每个数组是同尺寸、二维、单通道的 `uint8` 图像。调用方用 `frame[y, x]` 访问像素。

## 快速使用

从仓库根目录运行，使用 Python 3.9 或更高版本。只读帧时安装 NumPy 和 Pillow 即可，无需 PyTorch、OpenCV 或模型权重。

```sh
python -m pip install numpy Pillow
```

按输入来源选择一种调用方式，路径替换为本地文件或目录。

```python
from Utils.FrameInput import load_frames

images = load_frames("data/swipe_01/")
frames = load_frames("data/recording.csv", shape=(37, 49))
print(frames[0].shape)  # (49, 37)
```

**CSV 的参数是 (宽, 高)，数组形状是 (高, 宽)。** 参数沿用采集流程的顺序。宽高必须是正整数，不能根据记录长度判断方向。即使 CSV 有 `Size` 列，也需要显式传入 `shape`。

在已有 PyTorch 和 torchvision 的环境中，也可以从 [Utils.Dataset](../Utils/Dataset.py) 导入 `load_frames`。[pipeline.py](../pipeline.py) 保留了 `batch_read(path)`，并支持 `batch_read(csv_path, shape=(37, 49))`。原实验脚本仍按既有目录结构选择滑动序列，导入 CSV 时由调用方传入具体文件。

## 图像目录

- 每个文件对应一帧。只扫描当前目录，忽略子目录和不支持的后缀。支持 `.png`、`.jpg`、`.jpeg`、`.bmp`、`.tif`、`.tiff`，扩展名不区分大小写。
- 按文件名自然排序，数字段按数值比较。例如 `1.png`、`2.png`、`10.png`。排序键相同时按原文件名比较，例如 `01.png` 在 `1.png` 前面。
- 使用 Pillow 转为 8 位灰度（模式 `L`），多页文件只读取第一页。已经是 8 位灰度的图像保留原像素，不再归一化。需要逐像素比较时建议使用无损 PNG。
- 目录输入不传 `shape`。空目录、没有可用图像、图像损坏或尺寸不一致时停止读取，错误标明目录或问题文件。

## 电容矩阵 CSV

[独立读取函数](../Utils/CapImgCSV.py) 为 `read_capimg_csv(path, shape)`。文件采用 UTF-8（允许 BOM），列间以逗号分隔。表头必须有且只有一个 `Matrix` 列，匹配时忽略首尾空白和大小写。其他列不参与排序或计算。

以下三条记录均为合成数据，宽 3、高 2。

```csv
Index,Matrix,TimeStamp
3,"[ -10  0 10 20 30 40 ]",10
2,"[5, 0, 4, 1, 3, 2]",5
1,"[100 100 300 300 100 300]",0
```

1. 按文件中的记录顺序读取，跳过空行。每条记录的字段数必须与表头相同。含逗号的矩阵字段要用 CSV 双引号包裹。
2. 每帧使用一层方括号，内部是带可选正负号的十进制整数。整帧用空白或逗号分隔。不接受空元素、小数、NaN 或嵌套数组。
3. 每帧恰好有 `宽 × 高` 个值。从左到右、从上到下按行排列，不旋转或镜像。记录长度不符时报告文件、行号、预期值数量和实际数量。
4. 对每帧独立计算 `(值 - 最小值) / (最大值 - 最小值) * 255`，转为 `uint8` 时截去小数部分。恒定矩阵返回同尺寸的全零帧，以免除零。相同原始读数在不同帧中可能对应不同灰度。

非法记录会中止整个导入。跨行引号字段的行号是该记录结束的物理行号。该接口只处理矩阵 CSV，不能直接读取 JSON 或实验耗时表。

## 复现三帧验收

以下示例仅在临时目录写入合成 CSV，可直接运行。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from Utils.FrameInput import load_frames

with TemporaryDirectory() as directory:
    path = Path(directory) / "sample.csv"
    path.write_text(
        'Index,Matrix,TimeStamp\n'
        '3,"[ -10  0 10 20 30 40 ]",10\n'
        '2,"[5, 0, 4, 1, 3, 2]",5\n'
        '1,"[100 100 300 300 100 300]",0\n',
        encoding="utf-8",
    )
    frames = load_frames(path, shape=(3, 2))
    assert len(frames) == 3
    assert frames[0].tolist() == [[0, 51, 102], [153, 204, 255]]
    assert frames[1].tolist() == [[255, 0, 204], [51, 153, 102]]
    assert frames[2].tolist() == [[0, 0, 255], [255, 0, 255]]
```

在仓库根目录运行全部输入测试。

```sh
python -m unittest discover -s tests -v
```

[三帧对照测试](../tests/test_frame_import.py) 乱序创建 PNG，并将两种输入分别与手工计算的像素比较。它还用 37 × 49 的合成矩阵检查行边界。[图像测试](../tests/test_dataset.py) 和 [CSV 测试](../tests/test_capimg_csv.py) 覆盖格式、损坏文件、缺列、非法数值及尺寸错误。

[流水线兼容性测试](../tests/test_pipeline_input.py) 额外需要 OpenCV、PyTorch、torchvision、scikit-learn、SciPy 和 Matplotlib。缺少这些依赖时仅跳过这一项。所有测试均不加载模型，不评估认证准确率。
