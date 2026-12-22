# Adapted from CLAM, © Mahmood Lab, GPLv3. Modified 2026-12-22 by Path2Cell.
# See LICENSE-THIRD-PARTY and LICENSE-CLAM.md.
"""CLAM 组织分割与网格筛选。轮廓、孔洞和输出坐标均以最高分辨率为基准。"""

from pathlib import Path

import cv2
import numpy as np
import openslide


def _check_offsets(contour_fn, size, center_shift):
    """计算每个候选图块需要检查的点相对于左上角的偏移。"""
    if contour_fn == "basic":
        return [(0, 0)]
    cx, cy = size[0] // 2, size[1] // 2
    if contour_fn == "center":
        return [(cx, cy)]
    if contour_fn in ("four_pt", "four_pt_easy"):
        center_shift = 0.5
    elif contour_fn != "four_pt_hard":
        raise ValueError(f"未知的轮廓筛选方式 {contour_fn!r}")
    if not center_shift:
        return [(cx, cy)]
    dx, dy = int(cx * center_shift), int(cy * center_shift)
    return [(cx - dx, cy - dy), (cx + dx, cy + dy), (cx + dx, cy - dy), (cx - dx, cy + dy)]


class WholeSlideImage:
    def __init__(self, path):
        self.name = Path(path).stem
        self.wsi = openslide.open_slide(str(path))
        self.level_dim = self.wsi.level_dimensions
        width, height = self.level_dim[0]
        self.level_downsamples = [(width / w, height / h) for w, h in self.level_dim]
        self.contours_tissue = []
        self.holes_tissue = []

    def patch_size_level0(self, level, patch_size, custom_downsample=1):
        """先求在实际读取层取多少像素，再按两个轴各自的比例换算一次。"""
        read_size = int(patch_size * custom_downsample)
        return tuple(round(read_size * scale) for scale in self.level_downsamples[level])

    def segmentTissue(
        self,
        seg_level=0,
        sthresh=20,
        sthresh_up=255,
        mthresh=7,
        close=0,
        use_otsu=False,
        filter_params=None,
        ref_patch_size=512,
        exclude_ids=(),
        keep_ids=(),
    ):
        """按饱和度分割组织，用轮廓净面积及孔洞面积筛选有效区域。"""
        if seg_level < 0:
            seg_level = self.wsi.get_best_level_for_downsample(64)
        pixels = np.asarray(self.wsi.read_region((0, 0), seg_level, self.level_dim[seg_level]))
        saturation = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)[:, :, 1]
        blurred = cv2.medianBlur(saturation, mthresh)
        method = cv2.THRESH_BINARY | cv2.THRESH_OTSU if use_otsu else cv2.THRESH_BINARY
        _, mask = cv2.threshold(blurred, sthresh, sthresh_up, method)
        if close > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))

        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        self.contours_tissue = []
        self.holes_tissue = []
        if hierarchy is None:
            return

        filters = filter_params or {"a_t": 100, "a_h": 16, "max_n_holes": 8}
        scale = self.level_downsamples[seg_level]
        ref_area = int(ref_patch_size**2 / (scale[0] * scale[1]))
        # 先扣除全部孔洞判断净面积，再按面积保留最大的若干孔洞。
        parents = hierarchy[0, :, 3]
        holes = {}
        for idx in np.flatnonzero(parents >= 0):
            holes.setdefault(parents[idx], []).append(contours[idx])
        for idx in np.flatnonzero(parents == -1):
            contour = contours[idx]
            children = holes.get(idx, [])
            net_area = cv2.contourArea(contour) - sum(map(cv2.contourArea, children))
            if net_area <= filters["a_t"] * ref_area:
                continue
            largest = sorted(children, key=cv2.contourArea, reverse=True)[: filters["max_n_holes"]]
            self.contours_tissue.append((contour * scale).astype(np.int32))
            self.holes_tissue.append(
                [
                    (hole * scale).astype(np.int32)
                    for hole in largest
                    if cv2.contourArea(hole) > filters["a_h"] * ref_area
                ]
            )

        indices = sorted(set(keep_ids or range(len(self.contours_tissue))) - set(exclude_ids))
        self.contours_tissue = [self.contours_tissue[i] for i in indices]
        self.holes_tissue = [self.holes_tissue[i] for i in indices]

    def process_contour(
        self,
        cont,
        contour_holes,
        patch_level,
        save_path,
        patch_size=256,
        step_size=256,
        contour_fn="four_pt",
        use_padding=True,
        top_left=None,
        bot_right=None,
        center_shift=0.5,
    ):
        """按原先的 x、y 顺序生成网格，避免为每个轮廓创建进程池和候选坐标矩阵。"""
        width, height = self.level_dim[0]
        x, y, w, h = cv2.boundingRect(cont) if cont is not None else (0, 0, width, height)
        patch_w, patch_h = self.patch_size_level0(patch_level, patch_size)
        stop_x, stop_y = x + w, y + h
        if not use_padding:
            stop_x = min(stop_x, width - patch_w + 1)
            stop_y = min(stop_y, height - patch_h + 1)
        if top_left is not None:
            x, y = max(x, top_left[0]), max(y, top_left[1])
        if bot_right is not None:
            stop_x, stop_y = min(stop_x, bot_right[0]), min(stop_y, bot_right[1])

        offsets = _check_offsets(contour_fn, (patch_w, patch_h), center_shift)
        accept = all if contour_fn == "four_pt_hard" else any
        dx, dy = self.level_downsamples[patch_level]
        # 非整数倍率下先换算整个坐标再取整，避免步长误差随图块数累积。
        xs = np.rint(np.arange(x, stop_x, step_size * dx)).astype(np.int64).tolist()
        ys = np.rint(np.arange(y, stop_y, step_size * dy)).astype(np.int64).tolist()
        coords = []
        for left in xs:
            for top in ys:
                if cont is not None and not accept(
                    cv2.pointPolygonTest(cont, (left + ox, top + oy), False) >= 0 for ox, oy in offsets
                ):
                    continue
                center = (left + patch_w / 2, top + patch_h / 2)
                if any(cv2.pointPolygonTest(hole, center, False) > 0 for hole in contour_holes):
                    continue
                coords.append((left, top))
        if not coords:
            return {}, {}

        attrs = {
            "patch_size": patch_size,
            "patch_level": patch_level,
            "downsample": (dx, dy),
            "downsampled_level_dim": self.level_dim[patch_level],
            "level_dim": self.level_dim[patch_level],
            "name": self.name,
            "save_path": save_path,
        }
        return {"coords": np.asarray(coords, dtype=np.int64)}, {"coords": attrs}
