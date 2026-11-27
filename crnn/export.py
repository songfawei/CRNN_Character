"""导出 ONNX。

只导出 batch 维动态，宽高固定（48×320）——OCR 输入高度必须先固定，
宽度动态会让 CTC 的时间步变化，反而增加推理端复杂度。实测收益不值得。

用法：
    python -m crnn.export --weight crnn_runs/exp1/best.pth --out crnn_runs/exp1/model.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from crnn.charset import Charset
from crnn.model import build_model

ROOT = Path(__file__).resolve().parent.parent


def export(weight: str | Path, out: str | Path, opset: int = 12) -> Path:
    weight = Path(weight)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(weight, map_location="cpu")
    charset = Charset(ckpt["charset"])
    model = build_model(charset.num_classes)
    model.load_state_dict(ckpt["model"])
    model.eval()

    dummy = torch.zeros(1, 3, 48, 320, dtype=torch.float32)
    torch.onnx.export(
        model, dummy, str(out),
        input_names=["image"], output_names=["log_probs"],
        dynamic_axes={"image": {0: "batch"}, "log_probs": {0: "batch"}},
        opset_version=opset, do_constant_folding=True,
    )
    charset.save(out.parent / "charset.json")
    size = out.stat().st_size / (1024 * 1024)
    print(f"已导出 {out}（{size:.1f} MB），字符表 {out.parent/'charset.json'}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="导出 CRNN 为 ONNX")
    ap.add_argument("--weight", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=12)
    args = ap.parse_args()
    export(args.weight, args.out, args.opset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
