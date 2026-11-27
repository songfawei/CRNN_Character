"""从 VOC 字符级标注生成 CRNN 训练数据。

背景：IndustrialLabelTool 的 OCR 标注是「每个字符一个框，类别名就是字符」，
而 CRNN 需要「一张整行图 + 一行文本」。所以要把字符框按几何位置聚成行，
裁出整行图，再按 x 排序拼出文本。

既可直接跑命令行，也被 crnn.train 调用（`auto_prepare` 打开时）：

    python -m crnn.prepare_data --images 标注数据集/img --labels 标注数据集/label \
        --out data/rec_dataset

产物：
    <out>/crops/xxx_L00.jpg
    <out>/train.txt   相对路径 \t 文本
    <out>/val.txt
    <out>/dict.txt    每行一个字符
    <out>/report.txt  体检报告
"""

from __future__ import annotations

import argparse
import random
import string
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import List, Set, Tuple

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_ALLOWED = set(string.digits + string.ascii_uppercase)


class DataError(Exception):
    """数据集构建失败（目录缺失、无可用样本等）。"""


@dataclass
class Box:
    ch: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2


@dataclass
class Report:
    images: int = 0
    labels: int = 0
    samples: int = 0
    kept: int = 0
    dropped_gap: int = 0
    dropped_sparse: int = 0
    dropped_char: int = 0
    missing_image: int = 0
    unparsable: int = 0
    lines: List[str] = field(default_factory=list)

    def text(self) -> str:
        parts = [
            f"图片 {self.images}，标注 {self.labels}",
            f"合成样本 {self.samples}，保留 {self.kept}",
            f"剔除-间隙过大 {self.dropped_gap}",
            f"剔除-行过短 {self.dropped_sparse}",
            f"剔除-非法字符 {self.dropped_char}",
            f"有标注无图 {self.missing_image}",
            f"标注损坏 {self.unparsable}",
        ]
        return "\n".join(parts + self.lines)


@dataclass
class BuildResult:
    out: Path
    train: int
    val: int
    chars: List[str]
    report: str


def parse_voc(path: Path) -> Tuple[int, int, List[Box], List[str]]:
    problems: List[str] = []
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        return 0, 0, [], [f"XML 解析失败：{exc}"]

    w = h = 0
    size = root.find("size")
    if size is not None:
        try:
            w = int(float(size.findtext("width", "0")))
            h = int(float(size.findtext("height", "0")))
        except ValueError:
            problems.append("size 无法解析")

    boxes: List[Box] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if not name or bb is None:
            if bb is None:
                problems.append("存在缺 bndbox 的 object")
            continue
        try:
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (TypeError, ValueError):
            problems.append(f"坐标无效（{name}）")
            continue
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        boxes.append(Box(name, x1, y1, x2, y2))
    return w, h, boxes, problems


def cluster_rows(boxes: List[Box], overlap_thr: float = 0.5,
                 center_thr: float = 0.55) -> List[List[Box]]:
    """并查集聚行：垂直重叠够高且中心够近才算同一行。"""
    if not boxes:
        return []
    n = len(boxes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            inter = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
            union = max(a.y2, b.y2) - min(a.y1, b.y1)
            if union <= 0:
                continue
            if inter / union < overlap_thr:
                continue
            if abs(a.cy - b.cy) < center_thr * max(1.0, min(a.h, b.h)):
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra

    groups: dict = {}
    for idx, box in enumerate(boxes):
        groups.setdefault(find(idx), []).append(box)
    rows = [sorted(g, key=lambda b: b.x1) for g in groups.values()]
    rows.sort(key=lambda g: min(b.y1 for b in g))
    return rows


def build(images: Path, labels: Path, out: Path, val_ratio: float = 0.15,
          padding: int = 4, max_gap_ratio: float = 1.2,
          min_row_width_ratio: float = 0.2, seed: int = 20260101,
          allowed_chars: Set[str] | None = None, uppercase: bool = True,
          quiet: bool = False) -> BuildResult:
    """扫描标注目录，生成 crops 与 train/val/dict 清单。

    allowed_chars 是字符白名单：标注里偶尔会混入 `.` `\` 或小写字母，
    这些是录入噪声，不剔除会让字符表虚胖、模型学到错误类别。
    """
    images, labels, out = Path(images), Path(labels), Path(out)
    allowed = {c.upper() for c in (allowed_chars or DEFAULT_ALLOWED)}
    if not images.is_dir():
        raise DataError(f"图片目录不存在：{images}")
    if not labels.is_dir():
        raise DataError(f"标注目录不存在：{labels}")

    img_files = sorted(p for p in images.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not img_files:
        raise DataError(f"图片目录里没有图片：{images}")
    xml_files = {p.stem: p for p in labels.iterdir() if p.suffix.lower() == ".xml"}

    crops = out / "crops"
    crops.mkdir(parents=True, exist_ok=True)

    report = Report(images=len(img_files), labels=len(xml_files))
    per_image: List[Tuple[str, List[Tuple[Path, str, Tuple[int, int, int, int]]]]] = []

    total_imgs = len(img_files)
    for idx, img_path in enumerate(img_files, 1):
        if not quiet and (idx % 300 == 0 or idx == total_imgs):
            pct = idx / total_imgs
            print(f"\r  扫描标注 {idx}/{total_imgs} ({pct:.0%}) 已保留 {report.kept} ",
                  end="", flush=True)
        xml = xml_files.get(img_path.stem)
        if xml is None:
            report.missing_image += 1
            continue
        _, _, boxes, problems = parse_voc(xml)
        for p in problems:
            report.unparsable += 1
            report.lines.append(f"{img_path.name}: {p}")
        if not boxes:
            continue
        try:
            with Image.open(img_path) as im:
                iw, ih = im.size
        except OSError as exc:
            report.unparsable += 1
            report.lines.append(f"{img_path.name}: 图片读取失败 {exc}")
            continue

        rows_out = []
        for row in cluster_rows(boxes):
            raw_text = "".join(b.ch for b in row)
            text = raw_text.upper() if uppercase else raw_text
            report.samples += 1

            bad = sorted({c for c in text if c not in allowed})
            if bad:
                report.dropped_char += 1
                report.lines.append(
                    f"{img_path.name}: 含非法字符 {''.join(bad)!r}，原文 {raw_text!r}")
                continue

            widths = [b.w for b in row if b.w > 0]
            med_w = median(widths) if widths else 1.0
            gaps = [row[i + 1].x1 - row[i].x2 for i in range(len(row) - 1)]
            max_gap = max(gaps) if gaps else 0.0

            rect = (
                max(0, int(min(b.x1 for b in row)) - padding),
                max(0, int(min(b.y1 for b in row)) - padding),
                min(iw, int(max(b.x2 for b in row)) + padding),
                min(ih, int(max(b.y2 for b in row)) + padding),
            )
            row_w = rect[2] - rect[0]

            if max_gap > max_gap_ratio * med_w:
                report.dropped_gap += 1
                report.lines.append(f"{img_path.name}: 间隙 {max_gap:.0f}px 过大，"
                                    f"文本 '{text}'")
                continue
            if iw and row_w / iw < min_row_width_ratio:
                report.dropped_sparse += 1
                report.lines.append(f"{img_path.name}: 行宽仅占图宽 "
                                    f"{row_w/iw:.0%}，文本 '{text}'")
                continue
            rows_out.append((text, rect))

        if rows_out:
            per_image.append((img_path.stem, [(img_path, t, r) for t, r in rows_out]))

    if not quiet:
        print()   # 结束进度行，避免后续输出挤在同一行

    if not per_image:
        raise DataError(f"没有合成出任何样本，检查标注是否存在有效字符框\n"
                        f"报告：\n{report.text()}")

    rng = random.Random(seed)
    names = [n for n, _ in per_image]
    rng.shuffle(names)
    val_n = max(1, int(round(len(names) * val_ratio))) if len(names) >= 2 else 0
    val_set = set(names[:val_n])

    train_lines: List[str] = []
    val_lines: List[str] = []
    chars: dict = {}
    for stem, rows in per_image:
        for idx, (img_path, text, rect) in enumerate(rows):
            name = f"{stem}_L{idx:02d}.jpg"
            try:
                with Image.open(img_path) as im:
                    im.convert("RGB").crop(rect).save(crops / name, quality=95)
            except OSError:
                report.unparsable += 1
                continue
            for ch in text:
                chars.setdefault(ch, True)
            line = f"crops/{name}\t{text}"
            (val_lines if stem in val_set else train_lines).append(line)
            report.kept += 1

    if not train_lines:
        raise DataError("没有生成任何训练样本，检查标注质量与阈值")

    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8", newline="\n")
    (out / "val.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8", newline="\n")
    (out / "dict.txt").write_text(
        "\n".join(sorted(chars, key=lambda c: (not c.isdigit(), c))) + "\n",
        encoding="utf-8", newline="\n")
    (out / "report.txt").write_text(report.text(), encoding="utf-8", newline="\n")

    result = BuildResult(out, len(train_lines), len(val_lines), sorted(chars), report.text())
    if not quiet:
        print(report.text())
        print(f"\n训练 {result.train} 条，验证 {result.val} 条，"
              f"字符 {len(result.chars)} 类")
        print(f"产物目录：{out}")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="从 VOC 字符标注生成 CRNN 训练数据")
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--padding", type=int, default=4, help="行框四周外扩像素")
    ap.add_argument("--max-gap-ratio", type=float, default=1.2,
                    help="行内间隙超过 中位字宽×该值 判为漏标")
    ap.add_argument("--min-row-width-ratio", type=float, default=0.2,
                    help="行框宽度占图宽低于该值判为标注稀疏（宽幅图请调低）")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--allowed-chars", default="",
                    help="字符白名单，留空表示 0-9 与 A-Z")
    ap.add_argument("--no-uppercase", action="store_true",
                    help="不把标签转成大写")
    args = ap.parse_args()
    try:
        build(Path(args.images), Path(args.labels), Path(args.out),
              val_ratio=args.val_ratio, padding=args.padding,
              max_gap_ratio=args.max_gap_ratio,
              min_row_width_ratio=args.min_row_width_ratio, seed=args.seed,
              allowed_chars=set(args.allowed_chars) if args.allowed_chars else None,
              uppercase=not args.no_uppercase)
    except DataError as exc:
        raise SystemExit(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
