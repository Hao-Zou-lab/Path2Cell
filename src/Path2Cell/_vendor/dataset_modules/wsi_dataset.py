# Adapted from CLAM, © Mahmood Lab, GPLv3. Modified 2026-12-22 by Path2Cell.
# See LICENSE-THIRD-PARTY and LICENSE-CLAM.md.
"""在指定金字塔层读取正方形图块，保留原始倍率下的左上角坐标。"""

import numpy as np
from torch.utils.data import Dataset


class Wsi_Region(Dataset):
    def __init__(
        self,
        wsi_object,
        top_left=None,
        bot_right=None,
        level=0,
        patch_size=(256, 256),
        step_size=(256, 256),
        contour_fn="four_pt_hard",
        t=None,
        custom_downsample=1,
        use_center_shift=False,
    ):
        if not 0 <= level < len(wsi_object.level_dim):
            raise ValueError(f"切片没有第 {level} 层，共 {len(wsi_object.level_dim)} 层")
        self.wsi = wsi_object.wsi
        self.level = level
        self.transforms = t
        self.target_patch_size = patch_size
        # read_region 的大小和步长均以读取层为单位，只有位置以原始倍率为单位。
        self.patch_size = tuple(int(side * custom_downsample) for side in patch_size)
        step = int(step_size[0] * custom_downsample)
        self.ref_size = wsi_object.patch_size_level0(level, patch_size[0], custom_downsample)

        shift = 0.0
        if use_center_shift:
            overlap = 1 - step / self.patch_size[0]
            if overlap < 0.25:
                shift = 0.375
            elif overlap < 0.95:
                shift = 0.5
            else:
                shift = 0.625

        groups = []
        for contour, holes in zip(wsi_object.contours_tissue, wsi_object.holes_tissue):
            assets, _ = wsi_object.process_contour(
                contour,
                holes,
                level,
                "",
                patch_size=self.patch_size[0],
                step_size=step,
                contour_fn=contour_fn,
                top_left=top_left,
                bot_right=bot_right,
                center_shift=shift,
            )
            if assets:
                groups.append(assets["coords"])
        if not groups:
            raise ValueError(
                f"组织分割后没有有效图块，保留轮廓数为 {len(wsi_object.contours_tissue)}。"
                "请检查分割面积阈值 a_t、所选区域和图块大小。"
            )
        self.coords = np.vstack(groups)

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        coord = self.coords[idx]
        patch = self.wsi.read_region(tuple(coord), self.level, self.patch_size).convert("RGB")
        if self.patch_size != self.target_patch_size:
            patch = patch.resize(self.target_patch_size)
        return self.transforms(patch)
