# 已知问题

## 1. 导出 inference 模型失败（Paddle 3.x + PPCNetV4）

**现象**：`ocrlab export` 无法产出可用的 inference 模型。

两条官方路径都走不通：

| 模式 | 开关 | 结果 |
|---|---|---|
| PIR 静态图（默认） | `Global.export_with_pir=True` | 只产出 `inference.yml`（1KB），模型参数丢失。日志有 `Paddle static graph(PIR) not support input out tensor for now` |
| 旧 IR | `Global.export_with_pir=False` | `TypeError: multiply(): argument (position 1) must be Value, but got Variable`，栈在 `rec_lcnetv4.py:364` |

**已排除**：不是 paddle 版本问题。3.3.1 和 3.2.2（官方 v6 测试环境版本）都失败，
错误位置完全相同。

**判断**：PP-OCRv6 的 PPCNetV4 骨干用了 Paddle 3.x 静态图尚未适配的算子组合。
属于上游兼容性问题。

**已尝试并失败的方法**（`tools/try_export.py` 是复现脚本）：

| # | 方法 | 结果 |
|---|---|---|
| 1 | 官方 `export_model.py`，`export_with_pir=True` | 只产出 `inference.yml`，参数丢失 |
| 2 | 官方 `export_model.py`，`export_with_pir=False`（OldIrGuard） | `gelu(): must be Value, but got Variable` |
| 3 | 手动 `paddle.jit.to_static(full_graph=True)` + `jit.save` | jit.save 报成功，目录为空 |
| 4 | 手动 `paddle.jit.save(model, input_spec=...)` | 同上，报成功但无产物 |

**根因**：Paddle 3.x 的动态图由 PIR 构建，日志里反复出现
`Paddle static graph(PIR) not support input out tensor for now`。
切到旧 IR 又会与 PIR 构建的模型产生 `Value`/`Variable` 类型冲突。
即 **PPLCNetV4 骨干当前无法转入静态图**，属上游限制，与配置无关。

补充排查（已做）：

| 版本 | PIR 模式 | 旧 IR 模式 |
|---|---|---|
| paddle 3.3.1 | 只有 `inference.yml` | `gelu(): must be Value` |
| paddle 3.2.2 | 只有 `inference.yml` | 同上 |
| paddle 3.0.0 | 只有 `inference.yml` | 出 `inference.pdmodel`(125KB) 但**无 pdiparams** |

**重要参照**：官方 v6 推理模型解压后是 `inference.json` + `inference.pdiparams`（PIR 格式），
证明 **v6 在合适环境下是可导出的**，问题出在本机 Windows + Paddle 3.x 的组合上，
不是模型架构本身。

## 1b. ONNX 转换同样走不通（第二道独立的坎）

即使拿到静态图，转 ONNX 仍失败：

| 尝试 | 结果 |
|---|---|
| `pip install paddle2onnx`（2.1.0） | `ImportError: DLL load failed while importing paddle2onnx_cpp2py_export: 找不到指定的程序` |
| `paddlex --install paddle2onnx`（2.0.2rc3） | 同一个 DLL 错误 |
| `paddlex --paddle2onnx` | 报 `Paddle2ONNX is not available`（因为上面 import 就失败） |
| paddle 3.0.0 + paddle2onnx | paddle2onnx 要求 paddle ≥ 3.0.0.dev20250426，版本太旧被拒 |

**这个失败与模型无关**：paddle2onnx 的 C++ 扩展在 Windows 上加载不了，
换 PP-OCRv5 也一样卡住。

**如果 ONNX 是硬需求**：在 **Linux（WSL2 / Docker）** 里做导出和转换，
把 `best_accuracy.pdparams` 和 `resolved.yml` 拷过去执行，成功率最高。
Windows 原生环境不建议继续尝试。

## 1c. 社区方案的调研与实测（2026-11-25）

检索 GitHub / 社区后找到三个方案，全部实测：

| 来源 | 方案内容 | 实测结果 |
|---|---|---|
| Paddle2ONNX issue #1638 + CSDN | `paddle2onnx 2.1.0` 只与 `paddlepaddle==3.0.0.dev20250426` 这个 nightly 二进制兼容 | **该 nightly 已从源中清理**，`pip install` 回落成 3.0.0 稳定版，装不到 |
| PaddleOCR 讨论区（用户实测，Win11 + paddle-gpu 3.0.0） | 改 `ppocr/utils/export_model.py` 的条件为 `if False` 强制旧 IR | 用 `tools/patch_export.py` 打补丁实测：产出 `inference.pdmodel` 125KB + `.pdiparams.info`，**仍然没有 pdiparams**。补丁已自动还原 |
| CSDN《脱离 PaddlePaddle：PP-OCRv6 轻量 ONNX 服务》 | 不自己转，让 PaddleOCR 自动下载官方预转换 ONNX | 只能拿到官方通用模型，**不含自训权重**，对本项目无用 |

**关键差异**：社区成功案例的环境都是 **`paddlepaddle-gpu`**（带 CUDA 的构建），
本机是 **CPU 版**。CPU 版在旧 IR 路径下保存参数这一步失败——只写 `.pdiparams.info`
（参数索引），不写 `.pdiparams`（实际权重）。

**结论**：在当前 Windows + CPU 环境下，PP-OCR 静态图导出不可行（已排除 6 种方法）。
需要 Linux 环境，或带 NVIDIA 显卡 + `paddlepaddle-gpu` 的 Windows 机器。

`tools/patch_export.py` 保留，换到 Linux / GPU 环境后可直接复用。

**影响范围**：仅影响「导出成轻量部署模型 / 转 ONNX / 进 C++·移动端」。
**不影响 Python 环境内推理**——`ocrlab infer` 直接加载 `best_accuracy.pdparams`，实测正常。

**如果部署是刚需，两条路**：

- **A. 换 PP-OCRv5**：v5 用 PPLCNetV3，导出生态成熟。代价是放弃 v6 的精度提升，
  且需重跑数据（配置里 `model.version: v5` + 对应 preset，本项目结构支持扩展）。
- **B. 部署端直接用 checkpoint**：目标应用若也是 Python，安装 `paddlepaddle` +
  本项目的 `ocrlab` 即可调用，无需导出（体积 48MB，含优化器状态，可裁剪到约 20MB）。

**不建议**：等上游修复后再决定，因为时间不可控。

## 2. CPU 训练无法 bit 级复现

即使固定 `runtime.seed`，两次相同配置的训练 loss 仍会差 2% 左右
（实测 63.11 vs 64.27）。原因是 PaddlePaddle CPU 后端多线程浮点累加顺序不固定，
与种子无关。要完全复现需单线程（`paddle.set_num_threads(1)`），速度会慢 5~10 倍，不值得。

**实践建议**：对比实验时固定 `epoch_num` 与验证集，接受 ±2% 波动；
差异小于这个量级时不要下结论。

## 3. 训练日志里的 acc 会偏高

官方 `tools/program.py::eval` 在 Windows 上把 `max_iter` 设成 `len(dataloader)-1`，
丢掉最后一个 batch。因此训练日志里的 `acc` 是在**子集**上算的，会虚高。

实测：训练日志报 0.75，而 `ocrlab badcase` 用全部 30 条算出来是 0.667。

**结论**：以 `ocrlab badcase` 的准确率为准，不要看训练日志的 acc。
