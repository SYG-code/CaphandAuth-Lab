# 注册与逐帧认证

## 先检查资源

下面的命令只用 Python 标准库。将示例路径换成本地路径，去掉 `--check-only` 即运行原来的 VAE 计时实验。

```sh
python /repo/pipeline.py --check-only --users 0 1 \
  --model-dir /models --feature-model /weights/feature_swin.pth \
  --negative-root /data/public/agg \
  --train-root /data/Authentication/train/raw \
  --test-root /data/Authentication/test/raw
```

四个检测、跟踪、对齐权重在 `--model-dir` 下沿用 [README 中的文件名](../README.md#模型文件)。特征模型默认取同目录的 `feature_swin.pth`。该文件是完整的 PyTorch 模块，加载时会反序列化 Python 对象，只能使用来源可信且兼容的模型。

未传路径时，从仓库位置查找 `Models/` 和 `dataset/`。显式相对路径按创建 `PipelinePaths` 时的工作目录解析，之后更换目录不影响它。命令行默认检查用户 61 和 0–59，`--users` 可以改为实际的编号列表。

预检会一次报告不可读取的模型、空文件、Git LFS 指针和缺失的目录。实验入口还检查每个用户是否有支持的注册目录和 `control/` 下的认证序列目录。成功退出码为 0，缺项为 2。预检不解码样本、不加载模型，也不检查 torchvision 的预训练缓存。实际推理仍需有效图像、匹配的权重和运行依赖。

## 在 Python 中取得结果

```python
from pipeline import (
    PipelinePaths, authentication_result, batch_read, check_resources, register_result,
)

paths = PipelinePaths(
    model_dir="/models",
    feature_model="/weights/feature_swin.pth",
    negative_root="/data/public/agg",
)
check_resources(paths, stage="registration")
swipes = [batch_read("/data/Authentication/train/raw/0/d_q_c_di")]
reg = register_result(swipes, "svm", paths=paths)
print(reg.occ_name, reg.sample_count, reg.threshold, reg.timings)

frames = batch_read("/data/Authentication/test/raw/0/control/sequence_01")
result = authentication_result(frames, reg.classifier, reg.threshold, paths=paths)
for index, (score, passed) in enumerate(zip(result.scores, result.decisions)):
    print(index, score, result.threshold, passed)
print(result.accepted_count, result.acceptance_rate, result.timings)
```

注册接受多次滑动，五折交叉验证至少需要五个聚合样本。`sample_count` 是参与训练的特征数。注册检查五个模型文件和负样本目录。已有分类器时，`check_resources(paths, stage="authentication")` 只检查模型文件。使用内存帧的两种接口会自动执行相应预检。

| 分类器 | 每帧分数 | 判定 |
| --- | --- | --- |
| `svm` | 单类 SVM 的 `decision_function`，越大越接近注册类 | 分数 ≥ 注册阈值 |
| `vae` | 重建均方误差的相反数，越接近零越好 | 分数 ≥ 注册阈值 |

阈值选择将注册样本标为正类 0，负样本标为 1，在有限的 ROC 阈值中选择误接受率和误拒绝率最接近的一项，差距相同时取较高阈值。应配套使用注册得到的分类器和阈值。分数不代表概率，分类器的 `score()` 仅用于交叉验证。

例如阈值为 −1 时，分数 −2、−1、0 依次返回 `False, True, True`。结果按输入顺序覆盖每一帧，`acceptance_rate` 为通过帧数除以总帧数。接口不替调用方设定整次滑动的通过比例。空输入、非有限分数和非有限阈值会触发异常。

## 兼容计时调用

```python
from pipeline import register, authentication

clf, threshold, (sr, fe, ps) = register(swipes, "svm", paths=paths)
sr_auth, fe_auth = authentication(frames, clf, threshold, paths=paths)
```

`paths` 可省略。注册记录超分、特征提取、参数选择的总秒数，认证记录超分及特征提取与分类的每帧平均秒数。新结果的 `timings` 提供同样的元组，无需再次运行。实验仍向当前目录输出分号分隔的 `time_record_VAE.csv`，列名为 `SR, FE, PS, SR_auth, FE_auth`。

## 离线验证

在仓库根目录执行 `python -m unittest discover -s tests -p "test_pipeline*.py" -v`。资源测试只需标准库，合成分数测试需要 NumPy。替身模型测试使用 PyTorch、torchvision、OpenCV、Matplotlib、Pillow、SciPy 和 scikit-learn，缺少推理依赖时会跳过相关用例。测试用临时文件和合成图像，不需要真实手掌样本或实验权重。
