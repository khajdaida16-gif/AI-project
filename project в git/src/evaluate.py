"""Общие утилиты оценки: генерация изображений, FID, сборка модели.

Используется и ноутбуками, и (при желании) training-loop'ом. Поддерживает
класс-условную генерацию с classifier-free guidance (CFG).
"""

from __future__ import annotations

import inspect
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from .model import UNet
from .sampling import sample_images


def build_model_from_config(cfg: dict, device) -> UNet:
    model = UNet(
        img_channels=int(cfg.get("img_channels", 3)),
        base_ch=int(cfg.get("base_ch", 64)),
        time_dim=int(cfg.get("time_dim", 256)),
        dropout=float(cfg.get("dropout", 0.0)),
        num_classes=int(cfg.get("num_classes", 0)),
        attn_8x8=bool(cfg.get("attn_8x8", False)),
    )
    return model.to(device)


def compute_fid(generated_dir, reference_dir, mode: str = "clean") -> float:
    from cleanfid import fid

    signature = inspect.signature(fid.compute_fid).parameters
    kwargs = {}
    if "mode" in signature:
        kwargs["mode"] = mode
    if "num_workers" in signature:
        kwargs["num_workers"] = 0

    arguments = (str(generated_dir), str(reference_dir))
    try:
        score = fid.compute_fid(*arguments, **kwargs)
    except TypeError as exc:
        if "sqrtm()" not in str(exc) or "disp" not in str(exc):
            raise

        original_sqrtm = fid.linalg.sqrtm

        def sqrtm_compat(matrix, *args, **kwargs_inner):
            kwargs_inner.pop("disp", None)
            return original_sqrtm(matrix, *args, **kwargs_inner), None

        fid.linalg.sqrtm = sqrtm_compat
        try:
            score = fid.compute_fid(*arguments, **kwargs)
        finally:
            fid.linalg.sqrtm = original_sqrtm

    return float(score)


@torch.no_grad()
def generate_to_dir(
    model,
    diffusion,
    sampler: str,
    steps: int,
    n: int,
    out_dir,
    img_size: int = 32,
    img_channels: int = 3,
    device="cpu",
    batch_size: int = 50,
    seed: int = 42,
    class_ids=None,
    guidance: float = 1.0,
):
    """Сгенерировать n изображений и сохранить в out_dir. Возвращает время генерации (с)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()

    model.eval()
    collected = []
    total_generation = 0.0

    for start in range(0, n, batch_size):
        batch = min(batch_size, n - start)
        cids = class_ids[start:start + batch] if class_ids is not None else None

        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        x = sample_images(
            model,
            diffusion,
            n=batch,
            img_channels=img_channels,
            img_size=img_size,
            device=device,
            sampler=sampler,
            steps=steps,
            eta=0.0,
            seed=seed + start,
            class_ids=cids,
            guidance=guidance,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_generation += time.perf_counter() - started
        collected.append(x.cpu())

    x_all = torch.cat(collected, dim=0)
    for i in range(n):
        save_image((x_all[i].clamp(-1, 1) + 1) / 2, out_dir / f"{i:05d}.png")

    return total_generation


def balanced_class_ids(n: int, num_classes: int):
    """Равномерно распределить n сэмплов по классам 0..num_classes-1."""
    if num_classes <= 0:
        return None
    return [i % num_classes for i in range(n)]
