from __future__ import annotations

import os
from pathlib import Path

import imageio.v3 as iio
import numpy as np


def _read_with_opencv(path: Path) -> np.ndarray | None:
    try:
        import cv2
    except ImportError:
        return None

    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    if img.shape[2] >= 3:
        img = img[..., :3][:, :, ::-1]
    return img.astype(np.float32, copy=False)


def _read_with_openexr(path: Path) -> np.ndarray | None:
    try:
        import OpenEXR
        import Imath
    except ImportError:
        return None

    exr = OpenEXR.InputFile(str(path))
    dw = exr.header()["dataWindow"]
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1
    pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)

    channels = exr.header()["channels"].keys()
    channel_names = ["R", "G", "B"] if {"R", "G", "B"}.issubset(channels) else list(channels)[:3]
    planes = []
    for ch in channel_names:
        raw = exr.channel(ch, pixel_type)
        plane = np.frombuffer(raw, dtype=np.float32).reshape(height, width)
        planes.append(plane)
    exr.close()

    if len(planes) == 1:
        planes = planes * 3
    return np.stack(planes[:3], axis=-1)


def read_hdr_image(path: str | Path) -> np.ndarray:
    """
    Load EXR/HDR image in float32 RGB format [H, W, 3].
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {p}")

    img = _read_with_opencv(p)
    if img is None:
        try:
            img = iio.imread(p).astype(np.float32)
        except Exception:
            img = _read_with_openexr(p)
    if img is None:
        raise RuntimeError(
            f"Unable to read HDR/EXR image: {p}. Install opencv-python or OpenEXR."
        )

    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    if img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=2)
    return img[..., :3].astype(np.float32, copy=False)


def write_hdr_image(path: str | Path, image: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(image, dtype=np.float32)
    iio.imwrite(p, arr)
