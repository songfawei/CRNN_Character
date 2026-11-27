# 钢板喷印板号识别（CRNN）

仓库：<https://github.com/songfawei/CRNN_Character.git>

纯 CPU 可训练、可导出 ONNX 的端到端识别方案，用于识别钢板表面点阵喷码版号
（当前数据集为 10~11 位纯数字，如 `65405347200`；历史数据含字母，如 `6A0428000T`）。

> 前一版用过 PP-OCRv6，训练能跑通但静态图导出在 Windows + CPU 上无法完成，
> 换成本项目自建的 CRNN 后训练与导出都畅通。踩坑记录见 [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)。

## 当前成绩

权重 `crnn_runs/full_v1/weights/best.pth`，`tools/eval_crnn.py` 实测：

| 分组 | 准确率 |
|---|---|
| 全部 112 张 | 110/112 = **98.21%** |
| 训练集 95 张 | 93/95 = 97.89% |
| 验证集 17 张 | 17/17 = 100% |

验证集只有 17 张，100% 的统计意义很弱，别只盯这个数；真实泛化水平看「全部」这一行。

## 为什么是 CRNN

下表是**旧 200 张含字母数据集**上的对照（`crnn_runs/exp1`），结论依然成立：

| | PP-OCRv6 tiny | 本项目 CRNN |
|---|---|---|
| 全部 200 张准确率 | 72.0% | **91.0%** |
| 验证集 30 张 | 66.7% | **96.67%** |
| 训练耗时（CPU） | 11 分钟 / 30 epoch | **7.8 分钟 / 77 epoch** |
| 导出 ONNX | 失败（PIR 不支持 PPLCNetV4） | 一次成功 |

PP-OCR 的官方预训练权重是在自然场景文本上训的，分类头又是 6906 类，与本项目
十几类的小字符集不匹配，等于大部分参数用不上。CRNN 从头训、模型小（4.26M 参数），
反而收敛更快更准。

## 结构

```
输入 3×48×320 整行图
  → 6 层 Conv+BN+ReLU（宽度压到 40 个时间步）
  → BiLSTM(256×2) 建模水平方向上下文
  → FC 输出 40×C 的字符概率
  → CTC 解码（合并重复、去 blank）
```

高度 48 与宽度 320 都是固定值——OCR 输入尺寸不能随意变，否则 CTC 时间步会跟着变。
字符表（`charset.json`）中 blank 固定为 0，字符从 1 起，训练与推理必须用同一份。

## 目录

```
crnn/                核心代码
  model.py           CRNN 网络
  charset.py         字符表（blank=0，字符从 1 起）
  dataset.py         数据集与增强
  prepare_data.py    VOC 字符框 → 整行 crop + train/val 清单
  train.py           训练（配置驱动、自动备数据、best/last 双权重、断点续训）
  decode.py          CTC 解码、序列置信度、编辑距离
  export.py          导出 ONNX
  infer.py           推理（ONNX 优先，或直接上 pth）
  config/
    default.yaml     正式训练配置
    smoke.yaml       冒烟配置（只用 data/_smoke 的小样本，验证流程是否跑通）
data/rec_dataset/    训练数据（crops + train/val.txt + dict.txt + report.txt）
标注数据集/           原始图片与 VOC 标注（img/ + label/，只读）
tools/               辅助脚本
  eval_crnn.py       分组评估（全部/训练/验证）
  analyze_errors.py  错误分布分析（出错位置、字符混淆、高置信错误）
  check_edge_ink.py  裁剪质量检测（左右边缘笔画残留）
  probe_dataset.py   数据集摸底（字符框分布，只读）
docs/                已知问题与踩坑记录
tests/               单元测试与续训集成测试
crnn_runs/           训练产物
开始训练.bat         双击即用（读 default.yaml）
```

## 环境准备

下文所有命令都写成 `.venv/Scripts/python`，所以先建虚拟环境（Windows + CPU，实测 Python 3.10.6）：

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -U pip
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install pyyaml   # requirements.txt 暂未列出，必须先补
```

装完自检：

```bash
.venv/Scripts/python -c "import torch, onnxruntime, yaml; print(torch.__version__)"
```

## 快速开始

把图片和标注放进 `标注数据集/img` 与 `标注数据集/label`，然后：

**方式一：双击** `开始训练.bat`（等价于 `python -m crnn.train`，结束后暂停以便看结果）

**方式二：命令行**

```bash
# 训练：零参数也能跑，全部参数来自 crnn/config/default.yaml
.venv/Scripts/python -m crnn.train

# 换配置 / 临时覆盖某一项（不改文件）
.venv/Scripts/python -m crnn.train --config crnn/config/smoke.yaml
.venv/Scripts/python -m crnn.train --epochs 200 --lr 0.0005 --out crnn_runs/full_v2

# 评估（分组准确率 + 验证集错误明细）
.venv/Scripts/python tools/eval_crnn.py crnn_runs/full_v1/weights/best.pth

# 错误分析（优先用 crnn_runs/full_v1/model.onnx，没有则回退 pth；路径写死在脚本里）
.venv/Scripts/python tools/analyze_errors.py

# 导出 ONNX
.venv/Scripts/python -m crnn.export \
  --weight crnn_runs/full_v1/weights/best.pth \
  --out crnn_runs/full_v1/model.onnx

# 推理（单张或整个目录，--onnx 与 --weight 二选一）
.venv/Scripts/python -m crnn.infer --onnx crnn_runs/full_v1/model.onnx --image 板号.jpg
.venv/Scripts/python -m crnn.infer --weight crnn_runs/full_v1/weights/best.pth \
  --image data/rec_dataset/crops --limit 20
```

实测输出：`s_2026..._5_L00.jpg \t 65405347200 \t 0.9679`
（`文件名 \t 识别结果 \t 置信度`）。输入是**整行 crop**，不是整张原图——
传 `标注数据集/img` 里的原图会被压成 48×320 而失真。

> `default.yaml` 里 `epochs` 目前是 5（快速验证用），正式训练请改配置或加 `--epochs 200`。

## 配置文件

`crnn/config/default.yaml`，命令行参数优先级高于配置文件，可覆盖 `epochs` `batch`
`lr` `weight_decay` `workers` `patience` `save_period` `device` `extra_chars`。

| 段 | 键 | 说明 |
|---|---|---|
| data | `images` / `labels` | 原图目录 / VOC 标注目录 |
| data | `out` | 生成 crops 与清单的位置 |
| data | `auto_prepare` | 缺清单或标注有更新时自动重建（默认开） |
| data | `val_ratio` | 验证集比例，**按图片切分**而非按行，避免同图泄漏 |
| data | `padding` | 行框四周外扩像素，贴边字符可加大 |
| data | `max_gap_ratio` | 行内间隙 > 中位字宽×该值 判为漏标并剔除 |
| data | `min_row_width_ratio` | 行宽占图宽低于该值判为标注稀疏；宽幅留白多的图会误伤 |
| data | `allowed_chars` | 字符白名单，留空=0-9 与 A-Z，含其他字符的样本剔除 |
| data | `uppercase` | 标签转大写 |
| train | `epochs` `batch` `lr` `weight_decay` | 常规超参（AdamW + 余弦退火） |
| train | `workers` | 多进程读图；Windows 报错就改回 0 |
| train | `patience` | 验证集连续多少轮无提升就停（且 epoch ≥ 30） |
| train | `save_period` | 每 N 轮存一个 `epoch_N.pth`，0 关闭 |
| train | `extra_chars` | 强制加入字符表的字符，如 `"XYZ"` |
| output | `dir` | 权重、历史、`args.json` 写这里；目录已存在时自动改用 `xxx_2` |

## 数据集自动生成

`prepare_data` 把「每字符一个框」的 VOC 标注聚成「一张整行图 + 一行文本」：

1. 并查集聚行：垂直重叠 > 0.5 **且** 中心高度差 < 0.55×字框高 才算同一行；
2. 行内按 x 排序拼文本，四周外扩 `padding` 像素裁图；
3. 三道门禁剔除：行内间隙过大（漏标）、行宽占比过小（标注稀疏）、含非法字符（录入噪声）；
4. 按图片随机切分训练/验证，写 `train.txt` / `val.txt` / `dict.txt` / `report.txt`。

训练时是否重建由 `data/rec_dataset/.prepared` 判断：比对**标注文件名集合的指纹**
（不是 mtime——拷贝过来的文件会保留旧时间戳，靠 mtime 会漏判）以及目录最新修改时间。
想强制重建：

```bash
.venv/Scripts/python -m crnn.train --rebuild
# 或者手动单独跑，产物可先体检
.venv/Scripts/python -m crnn.prepare_data \
  --images 标注数据集/img --labels 标注数据集/label --out data/rec_dataset
```

`report.txt` 会写清每张图为什么被剔除，数据问题是本项目的主要瓶颈，出问题先看它。

建数据集之前会先做一次**字符覆盖校验**：`Charset.encode()` 遇到表外字符是静默跳过的
（`'6A0428000T'` 用数字表编码会变成 `'60428000'`），标签被削短却不报错。所以只要
train/val 里出现字符表没有的字符，训练会直接退出并列出缺哪些字。

## 测试

```bash
.venv/Scripts/python -m unittest discover -s tests -t . -v
```

`tests/test_train_guards.py`、`tests/test_charset.py` 是纯逻辑单测（毫秒级）；
`tests/test_resume_integration.py` 会用临时目录里合成的小权重真跑 1 个 epoch
（约 10 秒），验证续训的轮次守卫、历史续写与字符覆盖校验；`tests/test_eval_tool.py`
是评估脚本的冒烟。集成测试不碰 `crnn_runs/`。

当前共 22 项，全跑一遍约 22 秒。集成测试依赖 `data/rec_dataset/` 与
`crnn_runs/full_v1/weights/best.pth`（两者都不入库），缺失时自动 skip 而不是失败。

## 训练产物

```
crnn_runs/full_v1/
├── weights/
│   ├── best.pth        17MB  验证集最优 → 推理用（只含权重 + 字符表）
│   ├── last.pth        49MB  最近一轮   → 续训用（含优化器状态）
│   └── epoch_50.pth    49MB  定期快照   → save_period 控制
├── charset.json        字符表，推理必须配套使用
├── model.onnx          108KB 图结构
├── model.onnx.data     17MB  权重（ONNX 外部数据格式）
├── history.json        逐轮 loss / acc / CER
└── args.json           配置与命令行参数快照
```

**续训**（中断或想加轮次）：

```bash
.venv/Scripts/python -m crnn.train --resume crnn_runs/full_v1/weights/last.pth --epochs 200
```

续训会写回原来的 run 目录（不会另起一个），并从上次结束时的学习率接着衰减——
按新总轮数重算会把 lr 从 1.1e-4 拉回 8.6e-4，把收敛好的模型踢飞。
`history.json` 也是接着旧记录往后追加，不会把前几轮的曲线冲掉。

**用旧模型起步**（新实验、不继承轮次与优化器）：

```bash
.venv/Scripts/python -m crnn.train --init crnn_runs/full_v1/weights/best.pth
```

## 辅助工具

| 脚本 | 用途 |
|---|---|
| `tools/eval_crnn.py <pth>` | 全部/训练/验证 分组准确率 + 验证集错误明细 |
| `tools/analyze_errors.py` | 错误发生在第几位、字符混淆 Top10、高置信(≥0.9)错误（不会触发人工复核的那批最危险） |
| `tools/check_edge_ink.py` | 看像素判断左右边缘是否有被切掉的笔画（标注靠不住，只有像素知道真相） |
| `tools/probe_dataset.py` | 只读统计字符框分布，用来定聚行阈值 |

`analyze_errors.py` 里的模型路径是写死的（`crnn_runs/full_v1/model.onnx`），
换模型需要改脚本；`check_edge_ink.py` 会读 `标注数据集/img` 与 `data/clean_stems.txt`。

## 依赖

```
torch 2.14.1+cpu            onnxruntime 1.23.2   onnxscript 0.7.2
numpy 2.2.6                 pillow 12.x          pyyaml 6.0.2
```

`onnxscript` 是 torch 2.14 新导出器（dynamo）的必需依赖，缺了会报
`ModuleNotFoundError: No module named 'onnxscript'`。
`pyyaml` 是配置驱动的必需依赖，当前 `requirements.txt` 尚未列出，装完要补
`pip install pyyaml`。

## 当前状态与待办

- 当前数据集 112 张（112 标注），整行 10~11 位，均为数字，字符表只有 `0-9`
- 全量 **98.21%**（110/112），还剩 2 张错；验证集 17 张全对但样本太少
- `crnn_runs/full_v1` 的字符表是 17 类（含 `A E S T W X Z`），来自含字母的历史数据，
  对纯数字识别无影响；**换回含字母的数据必须重训并重建字符表**
- `data/rec_dataset/crops/` 里累计残留约 2.9 万张历史 crop，
  而当前清单只引用其中 112 张：`prepare_data` 只新增不清理，
  不影响训练，只占磁盘（同名覆盖是安全的，因为 crop 名由图片名 + 行号决定）
- 待办：扩数据（112 张太少，验证集仅 17 张，扩到几百张才能谈 99%）、加轻量自注意力层、
  更长训练、末尾字符后处理、打包单体 exe、`requirements.txt` 补 pyyaml

## 常见问题

| 现象 | 处理 |
|---|---|
| Windows 上 DataLoader 报错 / 卡住 | 配置里 `workers: 0` |
| 训练说「数据集已变化」并重建 | 正常，标注文件增删或改名会触发指纹变化 |
| 换了数据集但没重建 | `--rebuild` 强制重建 |
| 续训报「续训轮次不足」 | `--epochs` 必须大于权重里记录的轮次（默认配置只有 5），调大即可 |
| 训练启动就报「不在字符表中」 | 字符表与数据不一致（续训或 `--init` 换了数据集），补 `extra_chars` 或重训 |
| 输出目录多出 `full_v1_2` | 目录已存在不覆盖，换 `--out` 指定或手动清理 |
| 推理结果字符不在预期集合 | 检查 `charset.json` 是否与权重配套 |
