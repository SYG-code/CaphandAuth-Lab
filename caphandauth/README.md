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
python -m caphandauth calibrate --user alice --extractor-id my-encoder-v1 --genuine genuine_val.csv --impostor impostor_val.csv --max-observed-far 0.05
python -m caphandauth verify --user alice --extractor-id my-encoder-v1 --features attempt.csv
python -m caphandauth list
python -m caphandauth delete --user alice
```

默认档案目录是仓库根目录下的 `profiles/`，该目录已被 Git 忽略；可以用 `--profiles` 改到别的位置。重复注册同一用户时，只有显式加 `--replace` 才会覆盖旧档案。验证命令输出 JSON，其中 `results` 对输入每一行给出 `score` 和 `accepted`，分数越高越倾向通过。退出码 0 表示命令执行成功，即使某次验证被拒绝；输入或档案错误返回 2。

默认阈值 0 是 scikit-learn 单类 SVM 的判别边界。可以通过注册时的 `--threshold` 传入已知阈值，也可以在注册后用 `calibrate` 从**未参与注册**的本人和非本人验证向量更新阈值。`--max-observed-far` 是非本人验证行中允许通过的最大比例，范围为 0 到 1。输出包含新阈值、本人误拒比例、非本人误受比例和各自样本数；分数并列时会一起排除，以保证这批样本的误受比例不超过设定值。

这里的误受和误拒只针对提供的验证行。每行应代表一次独立验证尝试；如果一次滑动产生多帧，不能把相关帧当成独立尝试来声称整次认证的误受率。样本少或采集条件单一时，观测比例也不能推断真实使用中的误受率。阈值、特征模型和采集条件共同决定实际结果，本模块不提供未经验证的安全性能承诺。档案保存了从生物特征导出的支持向量，默认没有加密，应放在受访问控制的本地目录，不能提交到仓库。

Python 调用方可以使用 `fit_profile`、`save_profile`、`load_profile`，也可以把现有 `register(..., 'svm')` 返回的分类器和阈值传给 `profile_from_estimator` 后保存。验证输入仍须是同一提取器生成的二维特征矩阵。

当前仓库缺少 `feature_swin.pth`，所以这个命令不能直接把 CapImg CSV 或原始手掌图像变成特征向量。原始图像到特征的流程需要可用的模型权重和正在开发的数据输入接口。

运行本模块测试：

```sh
python -m unittest discover -s tests -p 'test_*profile*.py' -v
python -m unittest discover -s tests -p test_calibration.py -v
```
