"""切片预览、注意力热图和两个目标的四类空间分布图。"""

from __future__ import annotations

from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import rankdata


def _preview(slide, max_edge, level=-1):
    """分块缩放到预览尺寸，即使只有原图层也不需要整张图的像素缓冲区。"""
    if level < 0:
        factor = max(1.0, max(slide.level_dim[0]) / max_edge)
        level = slide.wsi.get_best_level_for_downsample(factor)
    if getattr(slide, "_preview_key", None) == (level, max_edge):
        return slide._preview

    width, height = slide.level_dim[level]
    dx, dy = slide.level_downsamples[level]
    scale = min(1.0, max_edge / max(width, height))
    out_w, out_h = max(1, round(width * scale)), max(1, round(height * scale))
    canvas = np.empty((out_h, out_w, 3), dtype=np.uint8)
    block = 2048
    for y in range(0, height, block):
        h = min(block, height - y)
        y0, y1 = round(y * out_h / height), round((y + h) * out_h / height)
        for x in range(0, width, block):
            w = min(block, width - x)
            x0, x1 = round(x * out_w / width), round((x + w) * out_w / width)
            if x0 == x1 or y0 == y1:
                continue
            origin = (round(x * dx), round(y * dy))
            tile = slide.wsi.read_region(origin, level, (w, h)).convert("RGB")
            canvas[y0:y1, x0:x1] = cv2.resize(
                np.asarray(tile), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA
            )

    slide._preview = canvas
    slide._preview_key = (level, max_edge)
    return canvas


def _boxes(coords, patch_size, scale):
    # 对左右边界分别取整，相邻图块使用同一条分界线。
    starts = np.rint(coords * scale).astype(int)
    ends = np.rint((coords + patch_size) * scale).astype(int)
    return np.column_stack((starts, np.maximum(starts + 1, ends)))


def _tissue_mask(slide, shape, scale):
    mask = np.zeros(shape, dtype=np.uint8)
    regions = zip(slide.contours_tissue, slide.holes_tissue)
    for contour, holes in sorted(regions, key=lambda pair: cv2.contourArea(pair[0]), reverse=True):
        cv2.fillPoly(mask, [(contour * scale).astype(np.int32)], 1)
        for hole in holes:
            cv2.fillPoly(mask, [(hole * scale).astype(np.int32)], 0)
    return mask


def save_attention_heatmap(
    scores: np.ndarray,
    coords: np.ndarray,
    output_path: str | Path,
    *,
    wsi_object,
    patch_size: tuple[int, int],
    cmap: str = "jet",
    alpha: float = 0.6,
    vis_level: int = -1,
    max_edge: int = 4096,
) -> Path:
    """仅在绘图时转换为百分位，重叠像素取图块分数的均值。"""
    image = _preview(wsi_object, max_edge, vis_level)
    scale = np.array(image.shape[1::-1]) / wsi_object.level_dim[0]
    boxes = _boxes(coords, patch_size, scale)
    ranks = rankdata(scores, method="average") / len(scores)
    values = np.zeros(image.shape[:2], dtype=np.float32)
    counts = np.zeros(image.shape[:2], dtype=np.uint32)
    for (x0, y0, x1, y1), rank in zip(boxes, ranks):
        values[y0:y1, x0:x1] += rank
        counts[y0:y1, x0:x1] += 1
    tissue = _tissue_mask(wsi_object, values.shape, scale)
    covered = (counts > 0) & (tissue > 0)
    np.divide(values, counts, out=values, where=covered)
    del counts, tissue

    color_map = getattr(cv2, f"COLORMAP_{cmap.upper()}", None)
    if color_map is None:
        raise ValueError(f"OpenCV 不支持色带 {cmap!r}")
    colors = cv2.applyColorMap(cv2.convertScaleAbs(values, alpha=255), color_map)
    colors = cv2.cvtColor(colors, cv2.COLOR_BGR2RGB)
    cv2.addWeighted(colors, alpha, image, 1 - alpha, 0, dst=colors)
    np.copyto(colors, image, where=~covered[:, :, None])
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(colors).save(output)
    return output


# 以图块类别编号索引 RGB 颜色。0 为未取样区域，1 至 4 分别为两者均低、仅 A、仅 B、双高。
_COLORS = np.array(
    [(255, 255, 255), (214, 216, 219), (232, 139, 136), (101, 152, 206), (154, 100, 178)],
    dtype=np.uint8,
)


def _legend(tags, value):
    for filename in ("msyh.ttc", "NotoSansCJK-Regular.ttc", "PingFang.ttc", "DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(filename, 18)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default()
    labels = [f"Colocation = {value:.4f}", "Neither", f"{tags[0]} only", f"{tags[1]} only", "Both"]
    widths = [round(font.getlength(text)) + 48 for text in labels]
    legend = Image.new("RGB", (sum(widths), 42), "white")
    draw = ImageDraw.Draw(legend)
    x = 12
    for idx, (text, width) in enumerate(zip(labels, widths)):
        if idx:
            draw.rectangle((x, 12, x + 17, 29), fill=tuple(_COLORS[idx]))
        draw.text((x + 24, 8), text, font=font, fill="black")
        x += width
    return legend


def _class_map(shape, boxes, groups):
    """重叠处取最近的图块中心，距离相同时按左上角坐标决定。"""
    classes = np.zeros(shape, dtype=np.uint8)
    distances = np.full(shape, np.inf, dtype=np.float32)
    for index in np.lexsort((boxes[:, 1], boxes[:, 0])):
        x0, y0, x1, y1 = boxes[index]
        region = np.s_[y0:y1, x0:x1]
        nearest = distances[region]
        y, x = np.ogrid[: nearest.shape[0], : nearest.shape[1]]
        d2 = (x + 0.5 - (x1 - x0) / 2) ** 2 + (y + 0.5 - (y1 - y0) / 2) ** 2
        classes[region][d2 < nearest] = groups[index]
        np.minimum(nearest, d2, out=nearest)
    return classes


def save_colocation_overlay(
    coords: np.ndarray,
    first_high: np.ndarray,
    second_high: np.ndarray,
    output_path: str | Path,
    *,
    wsi_object,
    value: float,
    patch_size_level0: tuple[int, int],
    tags: tuple[str, str],
    pure_path: str | Path,
    max_edge: int = 4096,
) -> Path:
    """使用同一组图块坐标与高注意力掩码生成叠加图和纯色图。"""
    image = _preview(wsi_object, max_edge)
    scale = np.array(image.shape[1::-1]) / wsi_object.level_dim[0]
    boxes = _boxes(coords, patch_size_level0, scale)
    groups = 1 + first_high.astype(np.uint8) + 2 * second_high.astype(np.uint8)
    classes = _class_map(image.shape[:2], boxes, groups)

    pure = _COLORS[classes]
    overlay = cv2.addWeighted(pure, 0.55, image, 0.45, 0)
    np.copyto(overlay, image, where=(classes == 0)[:, :, None])
    legend = _legend(tags, value)
    for pixels, path in ((overlay, Path(output_path)), (pure, Path(pure_path))):
        h, w = pixels.shape[:2]
        canvas = Image.new("RGB", (max(w, legend.width), h + legend.height), "white")
        canvas.paste(Image.fromarray(pixels), (0, 0))
        canvas.paste(legend, (0, h))
        canvas.thumbnail((max_edge, max_edge))
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(path)
    return Path(output_path)


def write_blockmap(path: str | Path, coords: np.ndarray, attention: np.ndarray) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as handle:
        handle.create_dataset("coords", data=coords)
        handle.create_dataset("attention_scores", data=attention)
    return output
