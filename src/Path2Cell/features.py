"""切片读取、组织分割和两套模型共享的特征缓存。"""

import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from ._vendor.dataset_modules.wsi_dataset import Wsi_Region
from ._vendor.wsi_core.WholeSlideImage import WholeSlideImage


@contextmanager
def atomic_path(path: Path):
    """写完再替换，避免将中断的提取结果当作完整缓存读取。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _segment(wsi, config, path, signature):
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("signature") == signature:
            wsi.contours_tissue = [np.asarray(c, np.int32) for c in data["tissue"]]
            wsi.holes_tissue = [[np.asarray(h, np.int32) for h in holes] for holes in data["holes"]]
            return

    wsi.segmentTissue(**config.parameters())
    data = {
        "signature": signature,
        "tissue": [c.tolist() for c in wsi.contours_tissue],
        "holes": [[h.tolist() for h in holes] for holes in wsi.holes_tissue],
    }
    with atomic_path(path) as temp:
        temp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


@contextmanager
def open_slide(path: Path, segmentation, cache_dir: Path):
    stat = path.stat()
    signature = json.dumps(
        {
            "path": str(path),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "segmentation": asdict(segmentation),
        },
        sort_keys=True,
    )
    wsi = WholeSlideImage(path)
    try:
        _segment(wsi, segmentation, cache_dir / f"{path.stem}_seg.json", signature)
        yield wsi, signature
    finally:
        wsi.wsi.close()


@torch.inference_mode()
def _extract(wsi, config, encoder, transform, device):
    patch = config.patching
    dataset = Wsi_Region(
        wsi,
        level=patch.level,
        patch_size=(patch.patch_size, patch.patch_size),
        step_size=(patch.step_size, patch.step_size),
        contour_fn=patch.contour_fn,
        t=transform,
        custom_downsample=patch.custom_downsample,
        use_center_shift=patch.use_center_shift,
    )
    loader = DataLoader(dataset, batch_size=patch.batch_size, num_workers=0)
    features = torch.empty((len(dataset), config.encoder.feature_dim), dtype=torch.float32)
    start = 0
    for images in loader:
        end = start + len(images)
        features[start:end].copy_(encoder(images.to(device)))
        start = end
    return dataset.coords, features


def slide_features(wsi, slide_signature, cache_path, config, encoder, transform, encoder_hash, device):
    # 批大小和目标分类器都不会改变图块的取样或预处理。
    patching = asdict(config.patching)
    patching.pop("batch_size")
    signature = json.dumps(
        {
            "slide": slide_signature,
            "patching": patching,
            "encoder": config.encoder.name,
            "image_size": config.encoder.image_size,
            "encoder_sha256": encoder_hash,
        },
        sort_keys=True,
    )
    if cache_path.is_file():
        with h5py.File(cache_path, "r") as store:
            if store.attrs.get("signature") == signature:
                return store["coords"][:], torch.from_numpy(store["features"][:])

    coords, features = _extract(wsi, config, encoder, transform, device)
    with atomic_path(cache_path) as temp, h5py.File(temp, "w") as store:
        store.create_dataset("coords", data=coords)
        store.create_dataset("features", data=features.numpy())
        store.attrs["signature"] = signature
    return coords, features
