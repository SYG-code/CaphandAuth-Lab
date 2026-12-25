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
python -m caphandauth verify-swipe --user alice --extractor-id my-encoder-v1 --features one_swipe.csv --min-frames 3 --min-pass-fraction 0.5
python -m caphandauth identify --extractor-id my-encoder-v1 --features one_swipe.csv --min-frames 3 --min-pass-fraction 0.5
python -m caphandauth list
python -m caphandauth delete --user alice
```

默认档案目录是仓库根目录下的 `profiles/`，该目录已被 Git 忽略；可以用 `--profiles` 改到别的位置。重复注册同一用户时，只有显式加 `--replace` 才会覆盖旧档案。验证命令输出 JSON，其中 `results` 对输入每一行给出 `score` 和 `accepted`，分数越高越倾向通过。退出码 0 表示命令执行成功，即使某次验证被拒绝；输入或档案错误返回 2。

`verify-swipe` 把 CSV 中的所有行视为**同一次滑动采集的不同帧**，逐帧使用档案里的 SVM 阈值，再统计通过的帧数和比例。必须显式指定最低帧数 `--min-frames` 与最低通过比例 `--min-pass-fraction`（大于 0、不超过 1），两个条件都满足才通过。输出包含整次滑动的 `accepted`、`reason`、总帧数及通过帧数和比例；帧数不足时返回 `insufficient_frames`。这个命令的退出码 0 表示通过、1 表示拒绝、2 表示输入或档案错误，便于其他程序调用。不要把多次尝试混进同一个 CSV；这两个条件应基于代表性的整次滑动验证数据确定，前面的逐行阈值校准结果并不等于整次滑动的误受率。

`identify` 用同一套逐帧判定条件检查目录中每个**提取器标识一致**的档案。恰好一个档案通过时返回 `status: "identified"` 和 `matched_user_id`，退出码为 0；无人通过、多人通过或帧数不足时分别返回 `no_match`、`ambiguous`、`insufficient_frames`，退出码为 1，多人通过时不自动选最高分。没有可用档案、档案损坏、特征维度不一致或输入错误返回 2。逐人校准的阈值不能直接证明这种 1:N 查找的可靠性；接入实际使用前，需要用已注册者、未注册者和不同档案规模下的整次滑动样本单独评估。参见 [NIST 对 1:N 生物特征匹配错误的说明](https://www.nist.gov/blogs/taking-measure/tale-two-errors-measuring-biometric-algorithms)。

默认阈值 0 是 scikit-learn 单类 SVM 的判别边界。可以通过注册时的 `--threshold` 传入已知阈值，也可以在注册后用 `calibrate` 从**未参与注册**的本人和非本人验证向量更新阈值。`--max-observed-far` 是非本人验证行中允许通过的最大比例，范围为 0 到 1。输出包含新阈值、本人误拒比例、非本人误受比例和各自样本数；分数并列时会一起排除，以保证这批样本的误受比例不超过设定值。

这里的误受和误拒只针对提供的验证行。每行应代表一次独立验证尝试；如果一次滑动产生多帧，不能把相关帧当成独立尝试来声称整次认证的误受率。样本少或采集条件单一时，观测比例也不能推断真实使用中的误受率。阈值、特征模型和采集条件共同决定实际结果，本模块不提供未经验证的安全性能承诺。档案保存了从生物特征导出的支持向量，默认没有加密，应放在受访问控制的本地目录，不能提交到仓库。

Python 调用方可以使用 `fit_profile`、`save_profile`、`load_profile`、`identify_swipe`，也可以把现有 `register(..., 'svm')` 返回的分类器和阈值传给 `profile_from_estimator` 后保存。验证输入仍须是同一提取器生成的二维特征矩阵。

当前仓库缺少 `feature_swin.pth`，所以这个命令不能直接把 CapImg CSV 或原始手掌图像变成特征向量。原始图像到特征的流程需要可用的模型权重和正在开发的数据输入接口。

运行本模块测试：

```sh
python -m unittest discover -s tests -p 'test_*profile*.py' -v
python -m unittest discover -s tests -p test_calibration.py -v
python -m unittest discover -s tests -p test_swipe_profile.py -v
python -m unittest discover -s tests -p test_identification_profile.py -v
```

## 检查与整理一次采集

`inspect-swipe` 直接读取一次 CapImg `Matrix` CSV 或一个灰度图目录，输出每帧的亮度范围、零值比例、恒定帧及与前一帧完全相同的帧号。CSV 必须显式指定矩阵的宽和高；帧号从 1 开始。这个命令只需 NumPy 和 Pillow，不加载特征模型。

```sh
python -m caphandauth inspect-swipe data/recording.csv --width 37 --height 49
python -m caphandauth inspect-swipe data/swipe_01 --export output/swipe_01
```

加 `--export` 会在**新的**输出目录里写入无损 PNG 和 `manifest.json`，保留原始帧号。目标目录已存在时命令会拒绝覆盖。只有显式加 `--drop-constant` 才会在导出时省略恒定帧；重复帧只报告，不自动删除，因为静止采集可能产生重复图像。CSV 的恒定矩阵经现有导入器转换后会成为全零帧；重复判断也基于转换后的灰度图。

这些指标仅描述采集数据本身，不能判断是否真的拍到手掌，也不能替代模型认证或证明生物识别性能。PNG 和档案仍属于可能敏感的生物特征数据，示例把导出目录放在已被 Git 忽略的 `output/` 下。
