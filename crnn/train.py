"""训练 CRNN 识别模型。

默认行为（零参数）：
    把图片和标注放进 标注数据集/{img,label} 后直接跑
        .venv/Scripts/python -m crnn.train
    会自动检查/重建数据集，再按 crnn/config/default.yaml 的参数训练。

    # 换配置文件
    .venv/Scripts/python -m crnn.train --config crnn/config/exp2.yaml
    # 临时覆盖某一项，不改文件
    .venv/Scripts/python -m crnn.train --epochs 200 --lr 0.0005

产物结构（对齐 YOLO 习惯）：

    <output.dir>/
    ├── weights/
    │   ├── best.pth        验证集最优，**推理用**（只含权重 + 字符表）
    │   ├── last.pth        最近一轮，**续训用**（含优化器状态）
    │   └── epoch_50.pth    定期快照（save_period 控制）
    ├── charset.json
    ├── history.json
    └── args.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from crnn.charset import Charset, missing_chars
from crnn.dataset import RecDataset, collate_ctc
from crnn.decode import edit_distance, greedy_decode
from crnn.model import build_model, count_params
from crnn.prepare_data import DataError, build as build_dataset

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "crnn" / "config" / "default.yaml"


def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"配置文件不存在：{path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    for section in ("data", "train", "output"):
        if section not in cfg:
            raise SystemExit(f"配置文件缺少 `{section}` 段：{path}")
    return cfg


def _abs(root: Path, p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (root / path)


def load_history(path: Path) -> list:
    """读已有的 history.json；不存在或损坏时返回空列表。

    续训时必须在旧历史上追加，而不是从零开始——否则一个 run 的
    history.json 只剩最后几轮，前面几轮的曲线就永久丢了。
    """
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def should_drop_last(num_samples: int, batch: int) -> bool:
    """是否丢掉最后一个不足 batch 的批次。

    只在余数恰好为 1 时丢：单个样本会让 BatchNorm 报错。
    余数更大时保留——原来 `num_samples > batch` 就丢整批，
    95 张配 batch 32 会每轮丢掉 31 张（33% 的样本永远看不到）。
    """
    if num_samples <= batch:
        return False
    return num_samples % batch == 1


def validate_resume_epochs(epochs: int, start_epoch: int) -> None:
    """续训前检查总轮数是否真的比当前轮次大。

    否则 range(start, epochs+1) 为空，训练循环一轮都不跑，
    却照样把 history.json 覆写成 []，看起来还像「训练成功」。
    """
    if start_epoch > epochs:
        raise SystemExit(
            f"续训轮次不足：权重已训到 epoch {start_epoch - 1}，而 --epochs={epochs}。\n"
            f"  训练循环会一轮都不执行。请把 --epochs 设成大于 {start_epoch - 1}，"
            f"或直接去掉 --resume 开新实验。")


def _labels_fingerprint(labels: Path) -> str:
    """标注目录指纹：JSON 文件数量 + 文件名集合的哈希。

    为什么不能只看 mtime：从别处复制过来的文件会保留原始修改时间，
    可能比标记文件还旧，于是「换了整个数据集却不重建」。
    文件名集合变了（增删、换成另一批）指纹必然变，这个判据可靠得多。
    """
    names = sorted(p.name for p in labels.iterdir() if p.suffix.lower() == ".xml")
    h = hashlib.md5()
    h.update(str(len(names)).encode("ascii"))
    for name in names:
        h.update(name.encode("utf-8", "ignore"))
    return h.hexdigest()


def ensure_dataset(cfg: Dict[str, Any], root: Path, force: bool = False
                   ) -> Tuple[Path, Path]:
    """确保训练清单存在；标注有更新时自动重建。"""
    d = cfg["data"]
    out = _abs(root, d["out"])
    train_txt, val_txt = out / "train.txt", out / "val.txt"
    labels, images = _abs(root, d["labels"]), _abs(root, d["images"])

    if not d.get("auto_prepare", True):
        if not train_txt.exists():
            raise SystemExit(
                f"数据清单不存在：{train_txt}\n"
                f"  auto_prepare 已关闭，请先手动运行 crnn.prepare_data"
            )
        return train_txt, val_txt

    need = force or not train_txt.exists() or not val_txt.exists()
    stamp = out / ".prepared"
    fp_now = _labels_fingerprint(labels) if labels.is_dir() else ""

    if not need and labels.is_dir():
        info: Dict[str, Any] = {}
        if stamp.exists():
            try:
                info = json.loads(stamp.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError, ValueError):
                info = {}
        if info.get("fingerprint") != fp_now:
            n_now = len(list(labels.glob("*.xml")))
            print(f"检测到标注集已变化（当前 {n_now} 个标注文件），重新生成数据集……")
            need = True
        else:
            newest = 0.0
            for folder in (labels, images):
                if folder.is_dir():
                    newest = max(newest, max(
                        (p.stat().st_mtime for p in folder.iterdir()), default=0.0))
            if newest > float(info.get("built_at", 0)):
                print("检测到标注内容有更新，重新生成数据集……")
                need = True

    if need:
        print(f"从标注生成数据集：{images} + {labels}")
        try:
            result = build_dataset(
                images, labels, out,
                val_ratio=float(d.get("val_ratio", 0.15)),
                padding=int(d.get("padding", 4)),
                max_gap_ratio=float(d.get("max_gap_ratio", 1.2)),
                min_row_width_ratio=float(d.get("min_row_width_ratio", 0.2)),
                seed=int(d.get("seed", 20260101)),
                allowed_chars=set(d["allowed_chars"]) if d.get("allowed_chars") else None,
                uppercase=bool(d.get("uppercase", True)),
            )
        except DataError as exc:
            raise SystemExit(str(exc))
        stamp.write_text(json.dumps({
            "fingerprint": fp_now,
            "built_at": time.time(),
            "built_time": datetime.now().isoformat(timespec="seconds"),
            "train": result.train,
            "val": result.val,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"数据集就绪：训练 {result.train}，验证 {result.val}，"
              f"字符 {len(result.chars)} 类\n")
    return train_txt, val_txt


def evaluate(model, loader, charset: Charset, device) -> tuple[float, float, list]:
    model.eval()
    correct = 0
    total = 0
    dist_sum = 0
    len_sum = 0
    details = []
    with torch.no_grad():
        for imgs, targets, target_lens in loader:
            imgs = imgs.to(device)
            log_probs = model(imgs)
            preds = greedy_decode(log_probs, charset)

            offset = 0
            for i, length in enumerate(target_lens.tolist()):
                gt = charset.decode(targets[offset:offset + length].tolist())
                offset += length
                pred = preds[i]
                if pred == gt:
                    correct += 1
                dist_sum += edit_distance(pred, gt)
                len_sum += max(1, len(gt))
                if len(details) < 60:
                    details.append((pred, gt))
                total += 1
    acc = correct / total if total else 0.0
    cer = dist_sum / len_sum if len_sum else 0.0
    return acc, cer, details


def schedule_lr(optimizer, base_lr: float, min_lr: float,
                epoch: int, total: int, start_epoch: int = 1) -> float:
    """按余弦退火算出本轮学习率并写入优化器。

    进度以 start_epoch 为 0 点、total 为终点。续训时把 base_lr 传成
    「上次结束时的学习率」，就能平滑接续；否则按新的总轮数重算，
    学习率会被重新拉高（实测 1.1e-4 → 8.6e-4），把收敛好的模型踢飞。
    """
    span = max(1, total - start_epoch + 1)
    ratio = (epoch - start_epoch) / span
    lr = min_lr + (base_lr - min_lr) * (1 + math.cos(math.pi * ratio)) / 2
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def save_ckpt(path: Path, model, charset: Charset, epoch: int, acc: float,
              best_acc: float, best_epoch: int = 0, lr: float | None = None,
              args=None, optimizer=None) -> None:
    """optimizer 为 None 时存「推理版」（best），否则存「续训版」（last / 快照）。"""
    payload = {
        "model": model.state_dict(),
        "charset": charset.chars,
        "epoch": epoch,
        "acc": acc,
        "best_acc": best_acc,
        "best_epoch": best_epoch,
        "lr": lr,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
        payload["args"] = args or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def unique_dir(base: Path) -> Path:
    """目录已存在则加 _2/_3 后缀，避免覆盖上一轮结果，也避免名字越拼越怪。"""
    if not base.exists():
        return base
    for i in range(2, 1000):
        candidate = base.parent / f"{base.name}_{i}"
        if not candidate.exists():
            return candidate
    raise SystemExit(f"无法为 {base} 找到可用目录")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="训练 CRNN（默认读取 crnn/config/default.yaml）")
    ap.add_argument("--config", help=f"配置文件，默认 {DEFAULT_CONFIG}")
    ap.add_argument("--out", help="输出目录，覆盖配置文件里的 output.dir")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--weight-decay", type=float, dest="weight_decay")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--save-period", type=int, dest="save_period")
    ap.add_argument("--device")
    ap.add_argument("--extra-chars", dest="extra_chars")
    ap.add_argument("--init", help="只加载权重（新实验用旧模型起步）")
    ap.add_argument("--resume", help="完整续训（恢复优化器与轮次），指向 last.pth")
    ap.add_argument("--rebuild", action="store_true", help="强制重建数据集")
    args = ap.parse_args()

    cfg = load_config(_abs(ROOT, args.config) if args.config else DEFAULT_CONFIG)
    t = cfg["train"]

    # 命令行优先级高于配置文件
    for name in ("epochs", "batch", "lr", "weight_decay", "workers",
                 "patience", "save_period", "device", "extra_chars"):
        value = getattr(args, name, None)
        if value is not None:
            t[name] = value

    out_base = _abs(ROOT, args.out or cfg["output"]["dir"])
    if args.resume:
        # 续训必须写回原来那个 run，不能另起目录，否则 best/last 会被拆散
        rp = Path(args.resume)
        out = rp.parent.parent if rp.parent.name == "weights" else rp.parent
        if not out.is_absolute():
            out = _abs(ROOT, out)
    else:
        out = unique_dir(out_base)
        if out != out_base:
            print(f"目录 {out_base.name} 已存在，本次改用 {out.name}（不覆盖上次结果）")
    weights_dir = out / "weights"
    out.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    train_txt, val_txt = ensure_dataset(cfg, ROOT, force=args.rebuild)
    data_dir = _abs(ROOT, cfg["data"]["out"])

    device = torch.device(t["device"])
    resume_state = torch.load(args.resume, map_location=device) if args.resume else None

    charset_path = out / "charset.json"
    if resume_state is not None:
        charset = Charset(resume_state["charset"])
        charset.save(charset_path)
        print(f"续训：沿用已有字符表 {len(charset.chars)} 类")
    elif args.init and charset_path.exists():
        charset = Charset.load(charset_path)
    else:
        texts = [line.split("\t")[1] for line in
                 train_txt.read_text(encoding="utf-8").splitlines() if "\t" in line]
        charset = Charset.from_texts(texts, t.get("extra_chars", "") or "")
        charset.save(charset_path)

    print(f"字符表 {len(charset.chars)} 类 + blank = {charset.num_classes} 类")
    print(f"字符：{''.join(charset.chars)}")

    # 建数据集前先校验覆盖：encode() 遇到表外字符是静默跳过的，
    # 标签会被削短而不报错（'6A0428000T' → '60428000'），训练出来的是错文本。
    all_texts = [line.split("\t")[1] for f in (train_txt, val_txt)
                 for line in f.read_text(encoding="utf-8").splitlines() if "\t" in line]
    lack = missing_chars(all_texts, charset)
    if lack:
        raise SystemExit(
            f"标签里有 {len(lack)} 个字符不在字符表中：{''.join(lack)}\n"
            f"  当前字符表：{''.join(charset.chars)}\n"
            f"  继续训练会把这些字符静默丢弃、标签被削短。\n"
            f"  续训或 --init 时请确认字符表与数据一致，"
            f"或在配置里用 extra_chars 补齐。")

    train_ds = RecDataset(train_txt, data_dir, charset, training=True, seed=0)
    val_ds = RecDataset(val_txt, data_dir, charset, training=False)
    print(f"训练 {len(train_ds)} 条，验证 {len(val_ds)} 条")

    batch = int(t["batch"])
    workers = int(t["workers"])
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True,
                              collate_fn=collate_ctc, num_workers=workers,
                              drop_last=should_drop_last(len(train_ds), batch))
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False,
                            collate_fn=collate_ctc, num_workers=workers)

    model = build_model(charset.num_classes).to(device)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    base_lr = float(t["lr"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr,
                                  weight_decay=float(t["weight_decay"]))
    min_lr = base_lr * 0.02

    start_epoch = 1
    best_acc = -1.0
    best_epoch = 0

    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
        if "optimizer" in resume_state:
            optimizer.load_state_dict(resume_state["optimizer"])
        start_epoch = int(resume_state.get("epoch", 0)) + 1
        validate_resume_epochs(int(t["epochs"]), start_epoch)
        best_acc = float(resume_state.get("best_acc", -1.0))
        best_epoch = int(resume_state.get("best_epoch", 0))
        # 从上次结束时的学习率接着衰减，而不是按新的总轮数重新拉高
        saved_lr = resume_state.get("lr")
        if saved_lr:
            base_lr = float(saved_lr)
            min_lr = base_lr * 0.02
            print(f"续训：学习率从 {base_lr:.2e} 接续衰减")
        else:
            print(f"警告：权重里没有 lr 记录（旧版保存），学习率会按配置的 "
                  f"{base_lr:.2e} 重新开始，可能把已收敛的模型踢飞")
        print(f"续训：从 epoch {start_epoch} 开始，此前最佳 {best_acc:.2%}")
    elif args.init:
        state = torch.load(args.init, map_location=device)
        sd = state["model"] if isinstance(state, dict) and "model" in state else state
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"加载初始权重：缺失 {len(missing)} 项，忽略 {len(unexpected)} 项")

    print(f"参数量 {count_params(model)/1e6:.2f}M，时间步 {model.time_steps}")
    print(f"epochs {t['epochs']}  batch {batch}  lr {base_lr}  "
          f"patience {t['patience']}")
    print(f"开始训练 {datetime.now():%H:%M:%S}，共 {t['epochs']} 轮，"
          f"从 epoch {start_epoch} 起\n")

    (out / "args.json").write_text(
        json.dumps({"config": cfg, "cli": vars(args)}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    epochs = int(t["epochs"])
    patience = int(t["patience"])
    save_period = int(t["save_period"])
    # 续训接着写旧的 history，否则前面几轮的曲线会被这份新列表冲掉
    history = load_history(out / "history.json") if resume_state is not None else []
    started = time.time()

    total_steps = len(train_loader)
    live = sys.stdout.isatty()

    def progress(msg: str) -> None:
        """终端里用 \\r 原地刷新；重定向到文件时逐行输出，保证日志可读。"""
        if live:
            print(f"\r{msg}", end="", flush=True)
        else:
            print(msg, flush=True)

    for epoch in range(start_epoch, epochs + 1):
        cur_lr = schedule_lr(optimizer, base_lr, min_lr, epoch, epochs, start_epoch)
        model.train()
        total_loss = 0.0
        steps = 0
        samples_done = 0
        epoch_start = time.time()
        for imgs, targets, target_lens in train_loader:
            imgs = imgs.to(device)
            log_probs = model(imgs).permute(1, 0, 2)          # T, B, C
            input_lengths = torch.full((imgs.size(0),), log_probs.size(0),
                                       dtype=torch.long)
            loss = ctc(log_probs, targets, input_lengths, target_lens)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()
            steps += 1
            samples_done += imgs.size(0)

            # 每 20 步刷一次进度；最后一步不刷，直接让位给「正在验证」
            if steps % 20 == 0 and steps != total_steps:
                elapsed = time.time() - epoch_start
                speed = samples_done / elapsed if elapsed > 0 else 0.0
                remain = (elapsed / steps) * (total_steps - steps) if steps else 0.0
                progress(f"  ep {epoch}/{epochs}  [{steps}/{total_steps}]  "
                         f"loss {total_loss / steps:.4f}  {speed:.0f} 样本/s  "
                         f"本轮剩余 {remain / 60:.1f}min")

        progress(f"  ep {epoch}/{epochs}  [{total_steps}/{total_steps}]  "
                 f"训练完成，正在验证 {len(val_ds)} 条……")

        acc, cer, _ = evaluate(model, val_loader, charset, device)
        avg_loss = total_loss / max(1, steps)
        epoch_used = (time.time() - epoch_start) / 60

        improved = acc > best_acc
        if improved:
            best_acc, best_epoch = acc, epoch

        # 先写轻量 best（仅提升时），再写完整 last（每轮都写，中断不丢）
        if improved:
            save_ckpt(weights_dir / "best.pth", model, charset, epoch, acc, best_acc,
                      best_epoch, cur_lr)
        save_ckpt(weights_dir / "last.pth", model, charset, epoch, acc, best_acc,
                  best_epoch, cur_lr, args=t, optimizer=optimizer)
        if save_period > 0 and epoch % save_period == 0:
            save_ckpt(weights_dir / f"epoch_{epoch}.pth", model, charset, epoch, acc,
                      best_acc, best_epoch, cur_lr, args=t, optimizer=optimizer)

        history.append({"epoch": epoch, "loss": avg_loss, "acc": acc, "cer": cer})
        if live:
            # 用空格抹掉「正在验证」那行，终端里每轮只留一条结果
            print("\r" + " " * 90 + "\r", end="", flush=True)
        print(f"  {'OK ' if improved else '   '}ep {epoch}/{epochs}  "
              f"acc {acc:.2%}  CER {cer:.2%}  loss {avg_loss:.4f}  "
              f"lr {cur_lr:.2e}  本 {epoch_used:.1f}min  "
              f"总 {(time.time() - started) / 60:.1f}min", flush=True)

        if epoch - best_epoch >= patience and epoch >= 30:
            print(f"验证集连续 {patience} 轮无提升，提前停止")
            break

    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    bar = "=" * 66
    print(f"\n{bar}")
    print(f"  训练结束")
    print(f"  最佳整行准确率   {best_acc:.2%}（epoch {best_epoch}）")
    print(f"  总耗时           {(time.time() - started) / 60:.1f} 分钟")
    print(f"  推理用权重       {weights_dir / 'best.pth'}")
    print(f"  续训用权重       {weights_dir / 'last.pth'}")
    print(bar)

    # 双击运行时窗口会立刻关闭，看不到结果；交互式终端下停一下
    if sys.stdin.isatty() and not os.environ.get("CRNN_NO_PAUSE"):
        try:
            input("\n按回车键退出……")
        except (EOFError, KeyboardInterrupt):
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
