from __future__ import annotations

import torch


@torch.no_grad()
def run_tiled_inference(
    model: torch.nn.Module,
    x: torch.Tensor,
    tile_size: int = 256,
    overlap: int = 32,
) -> torch.Tensor:
    """
    Run overlap-add tiled inference for large images.

    Args:
        model: Denoiser model.
        x: Tensor shaped [B, C, H, W].
        tile_size: Square tile size.
        overlap: Overlap in pixels between neighboring tiles.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor [B, C, H, W], got {x.shape}.")
    if tile_size <= overlap:
        raise ValueError("tile_size must be larger than overlap.")

    b, _, h, w = x.shape
    if b != 1:
        raise ValueError("Tiled inference currently supports batch size 1.")

    step = tile_size - overlap
    y_acc = None
    w_acc = x.new_zeros((1, 1, h, w))

    win_1d = torch.hann_window(tile_size, device=x.device, dtype=x.dtype).clamp_min(1e-3)
    win_2d = (win_1d[:, None] * win_1d[None, :])[None, None, :, :]

    ys = list(range(0, max(1, h - tile_size + 1), step))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if not ys or ys[-1] != h - tile_size:
        ys.append(max(0, h - tile_size))
    if not xs or xs[-1] != w - tile_size:
        xs.append(max(0, w - tile_size))

    for y0 in ys:
        for x0 in xs:
            y1 = min(y0 + tile_size, h)
            x1 = min(x0 + tile_size, w)
            y0 = y1 - tile_size
            x0 = x1 - tile_size

            tile = x[:, :, y0:y1, x0:x1]
            pred = model(tile)
            if y_acc is None:
                y_acc = x.new_zeros((1, pred.shape[1], h, w))
            y_acc[:, :, y0:y1, x0:x1] += pred * win_2d
            w_acc[:, :, y0:y1, x0:x1] += win_2d

    if y_acc is None:
        raise RuntimeError("No tiles were processed.")
    return y_acc / w_acc.clamp_min(1e-6)
