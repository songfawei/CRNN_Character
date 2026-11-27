"""只读诊断：统计标注数据集的字符框分布，不做任何写操作。

用于确定行级合成算法的阈值，以及发现异常标注。
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path


def parse_voc(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = int(size.findtext("width", "0"))
    h = int(size.findtext("height", "0"))
    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        try:
            x1 = float(bb.findtext("xmin"))
            y1 = float(bb.findtext("ymin"))
            x2 = float(bb.findtext("xmax"))
            y2 = float(bb.findtext("ymax"))
        except (TypeError, ValueError):
            continue
        boxes.append({"ch": name, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return w, h, boxes


def cluster_rows(boxes, overlap_thr=0.5, center_thr=0.5):
    """按垂直重叠 + y 中心距离聚行，返回 [ [box,...], ... ]，行已按 y 排序。"""
    if not boxes:
        return []
    hs = [b["y2"] - b["y1"] for b in boxes]
    avg_h = sum(hs) / len(hs) if hs else 1.0
    items = sorted(boxes, key=lambda b: (b["y1"] + b["y2"]) / 2)
    rows = []
    for b in items:
        cy = (b["y1"] + b["y2"]) / 2
        placed = False
        for row in rows:
            r_top = min(r["y1"] for r in row)
            r_bot = max(r["y2"] for r in row)
            r_cy = (r_top + r_bot) / 2
            inter = max(0.0, min(b["y2"], r_bot) - max(b["y1"], r_top))
            union = max(b["y2"], r_bot) - min(b["y1"], r_top)
            ov = inter / union if union > 0 else 0.0
            if ov > overlap_thr and abs(cy - r_cy) < center_thr * avg_h:
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])
    return rows


def main(img_dir: Path, label_dir: Path | None = None) -> None:
    label_dir = label_dir or img_dir
    jpgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() == ".jpg")
    xmls = {p.stem: p for p in label_dir.iterdir() if p.suffix.lower() == ".xml"}

    orphan = [p.name for p in jpgs if p.stem not in xmls]
    print(f"图片 {len(jpgs)} 张，标注 {len(xmls)} 份，无标注 {len(orphan)} 张")

    char_counter = Counter()
    n_obj_counter = Counter()
    row_counter = Counter()
    sizes = Counter()
    no_xml, empty_xml = [], []
    weird = []
    row_texts = []

    for jpg in jpgs:
        xml = xmls.get(jpg.stem)
        if xml is None:
            no_xml.append(jpg.name)
            continue
        w, h, boxes = parse_voc(xml)
        sizes[f"{w}x{h}"] += 1
        if not boxes:
            empty_xml.append(jpg.name)
            continue
        n_obj_counter[len(boxes)] += 1
        for b in boxes:
            char_counter[b["ch"]] += 1
            if not (b["x2"] > b["x1"] and b["y2"] > b["y1"]):
                weird.append(f"{jpg.name} 零面积框 {b}")
            if b["x1"] < -1 or b["y1"] < -1 or b["x2"] > w + 1 or b["y2"] > h + 1:
                weird.append(f"{jpg.name} 越界框 {b} (图 {w}x{h})")
        rows = cluster_rows(boxes)
        row_counter[len(rows)] += 1
        for row in rows:
            row.sort(key=lambda b: b["x1"])
            row_texts.append("".join(b["ch"] for b in row))

    print("\n--- 图像尺寸 ---")
    for k, v in sizes.most_common():
        print(f"  {k}: {v}")

    print("\n--- 每图字符框数量分布 ---")
    for k in sorted(n_obj_counter):
        print(f"  {k} 个: {n_obj_counter[k]} 张")

    print("\n--- 每图行数分布 ---")
    for k in sorted(row_counter):
        print(f"  {k} 行: {row_counter[k]} 张")

    print(f"\n--- 字符集（{len(char_counter)} 类）---")
    print("  " + " ".join(sorted(char_counter)))

    print("\n--- 合成文本（前 30 条）---")
    for t in row_texts[:30]:
        print(f"  {t}")
    print(f"  共 {len(row_texts)} 条行样本，长度分布：",
          dict(sorted(Counter(len(t) for t in row_texts).items())))

    print(f"\n--- 异常 ---")
    print(f"  无标注图 {len(no_xml)} 张")
    print(f"  空标注图 {len(empty_xml)} 张")
    print(f"  几何异常 {len(weird)} 条")
    for x in weird[:10]:
        print(f"    {x}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
