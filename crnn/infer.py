"""推理：优先用 ONNX Runtime，没有 onnx 时回退到 PyTorch。

用法：
    python -m crnn.infer --model crnn_runs/exp1/model.onnx --image 板号.jpg
    python -m crnn.infer --weight crnn_runs/exp1/best.pth --image 图片目录
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image

from crnn.charset import Charset
from crnn.dataset import IMG_H, IMG_W
from crnn.decode import greedy_decode, sequence_confidence
from crnn.model import build_model

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def preprocess(path: str | Path) -> np.ndarray:
    """与训练严格一致：RGB → resize(320,48) → /255-0.5 → CHW → 加 batch。"""
    img = Image.open(path).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, 0)


class TorchRecognizer:
    def __init__(self, weight: str | Path, device: str = "cpu"):
        ckpt = torch.load(weight, map_location=device)
        self.charset = Charset(ckpt["charset"])
        self.model = build_model(self.charset.num_classes)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.device = device

    def predict(self, image_path: str | Path) -> Tuple[str, float]:
        x = torch.from_numpy(preprocess(image_path))
        with torch.no_grad():
            log_probs = self.model(x)
        return (greedy_decode(log_probs, self.charset)[0],
                sequence_confidence(log_probs, self.charset)[0])


class OnnxRecognizer:
    def __init__(self, onnx_path: str | Path, charset_path: str | Path | None = None):
        import onnxruntime as ort
        onnx_path = Path(onnx_path)
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.charset = Charset.load(charset_path or onnx_path.parent / "charset.json")

    def predict(self, image_path: str | Path) -> Tuple[str, float]:
        x = preprocess(image_path)
        out = self.sess.run(None, {self.input_name: x})[0]
        log_probs = torch.from_numpy(out)
        return (greedy_decode(log_probs, self.charset)[0],
                sequence_confidence(log_probs, self.charset)[0])


def predict_dir(rec, folder: Path, limit: int | None = None) -> List[Tuple[str, str, float]]:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if limit:
        files = files[:limit]
    out = []
    for f in files:
        text, score = rec.predict(f)
        out.append((f.name, text, score))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="CRNN 推理")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--onnx", help="onnx 模型路径")
    g.add_argument("--weight", help="pth 权重路径")
    ap.add_argument("--image", required=True, help="图片或目录")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    rec = (OnnxRecognizer(args.onnx) if args.onnx
           else TorchRecognizer(args.weight, args.device))

    target = Path(args.image)
    if target.is_dir():
        for name, text, score in predict_dir(rec, target, args.limit):
            print(f"{name}\t{text}\t{score:.4f}")
    else:
        text, score = rec.predict(target)
        print(f"{target.name}\t{text}\t{score:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
