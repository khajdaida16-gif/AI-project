import csv
from pathlib import Path
import re

import torch
import torch.nn.functional as F
import yaml

from .data import get_dataloaders
from .diffusion import GaussianDiffusion
from .model import UNet


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare_eval_pair(cfg, device, num_workers=0, train_eval_size=None):
    loaders = get_dataloaders(
        dataset=cfg.get("dataset", "cifar10"),
        data_dir=cfg.get("data_dir", "./data"),
        img_size=int(cfg.get("img_size", 32)),
        batch_size=int(cfg.get("batch_size", 128)),
        num_workers=int(num_workers),
        seed=int(cfg.get("seed", 42)),
        classes=cfg.get("classes", [3, 5, 7]),
        train_eval_size=train_eval_size,
    )
    diffusion = GaussianDiffusion(
        timesteps=int(cfg.get("timesteps", 1000)),
        schedule=cfg.get("schedule", "linear"),
        beta_start=float(cfg.get("beta_start", 1e-4)),
        beta_end=float(cfg.get("beta_end", 0.02)),
        device=device,
    )
    model = UNet(
        img_channels=int(cfg.get("img_channels", 3)),
        base_ch=int(cfg.get("base_ch", 64)),
        time_dim=int(cfg.get("time_dim", 256)),
        dropout=float(cfg.get("dropout", 0.0)),
        num_classes=int(cfg.get("num_classes", 0)),
        attn_8x8=bool(cfg.get("attn_8x8", False)),
    ).to(device)
    model.eval()
    return loaders["train_eval"], loaders["val"], diffusion, model


def prepare_eval(cfg, device, num_workers=0, train_eval_size=None):
    _, val_loader, diffusion, model = prepare_eval_pair(
        cfg, device, num_workers=num_workers, train_eval_size=train_eval_size
    )
    return val_loader, diffusion, model


def find_ema_checkpoints(run_dir):
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / "checkpoints"
    paths = {}
    for path in ckpt_dir.glob("ema_epoch_*.pt"):
        m = re.search(r"ema_epoch_(\d+)\.pt$", path.name)
        if m:
            paths[int(m.group(1))] = path
    best_path = ckpt_dir / "ema_best.pt"
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    best_epoch = int(ckpt.get("epoch", 0))
    paths[best_epoch] = best_path
    return [(epoch, paths[epoch]) for epoch in sorted(paths)]


@torch.no_grad()
def evaluate_loss(
    model,
    diffusion,
    loader,
    device,
    num_classes=0,
    protocol="random",
    t_grid_size=8,
    seed=42,
):
    if protocol not in ("random", "fixed_grid"):
        raise ValueError(f"Unknown protocol: {protocol}")

    was_training = model.training
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    t_grid = torch.linspace(0, diffusion.timesteps - 1, t_grid_size).long()
    losses = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device) if num_classes > 0 else None
        b = x.size(0)

        if protocol == "random":
            t = torch.randint(0, diffusion.timesteps, (b,), generator=generator).long().to(device)
            noise = torch.randn(x.shape, generator=generator).to(device)
            x_t, noise = diffusion.q_sample(x, t, noise)
            pred = model(x_t, t, y)
            chunk_losses = [F.mse_loss(pred, noise).item()]
        else:
            idx_chunks = torch.chunk(torch.arange(b), min(t_grid_size, b))
            chunk_losses = []
            for k, idx in enumerate(idx_chunks):
                xb = x[idx]
                tb = torch.full((xb.size(0),), int(t_grid[k % t_grid_size]), device=device, dtype=torch.long)
                nb = torch.randn(xb.shape, generator=generator).to(device)
                x_t, noise = diffusion.q_sample(xb, tb, nb)
                yb = y[idx] if y is not None else None
                pred = model(x_t, tb, yb)
                chunk_losses.append(F.mse_loss(pred, noise).item())

        losses.append(sum(chunk_losses) / max(len(chunk_losses), 1))

    if was_training:
        model.train()
    return sum(losses) / max(len(losses), 1)


def evaluate_checkpoints(
    run_dir,
    config_path,
    device,
    protocol="random",
    seed=42,
    t_grid_size=8,
    num_workers=0,
    checkpoints=None,
    save_csv=None,
):
    run_dir = Path(run_dir)
    cfg = load_yaml(config_path)
    val_loader, diffusion, model = prepare_eval(cfg, device, num_workers=num_workers)
    num_classes = int(cfg.get("num_classes", 0))
    paths = checkpoints if checkpoints is not None else find_ema_checkpoints(run_dir)

    rows = []
    for epoch, path in paths:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.eval()
        value = evaluate_loss(
            model,
            diffusion,
            val_loader,
            device,
            num_classes=num_classes,
            protocol=protocol,
            t_grid_size=t_grid_size,
            seed=seed,
        )
        rows.append(
            {
                "epoch": int(ckpt.get("epoch", epoch)),
                "path": Path(path).name,
                "best_val_logged": ckpt.get("best_val"),
                "val_recomputed": value,
            }
        )

    if save_csv is not None:
        save_csv = Path(save_csv)
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["epoch", "path", "best_val_logged", "val_recomputed"]
        with open(save_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return rows


def evaluate_checkpoints_pair(
    run_dir,
    config_path,
    device,
    protocol="random",
    seed=42,
    t_grid_size=8,
    num_workers=0,
    train_eval_size=1500,
    checkpoints=None,
    save_csv=None,
):
    cfg = load_yaml(config_path)
    train_eval_loader, val_loader, diffusion, model = prepare_eval_pair(
        cfg, device, num_workers=num_workers, train_eval_size=train_eval_size
    )
    num_classes = int(cfg.get("num_classes", 0))
    paths = checkpoints if checkpoints is not None else find_ema_checkpoints(run_dir)

    rows = []
    for epoch, path in paths:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.eval()
        train_value = evaluate_loss(
            model,
            diffusion,
            train_eval_loader,
            device,
            num_classes=num_classes,
            protocol=protocol,
            t_grid_size=t_grid_size,
            seed=seed,
        )
        val_value = evaluate_loss(
            model,
            diffusion,
            val_loader,
            device,
            num_classes=num_classes,
            protocol=protocol,
            t_grid_size=t_grid_size,
            seed=seed,
        )
        rows.append(
            {
                "epoch": int(ckpt.get("epoch", epoch)),
                "path": Path(path).name,
                "train_recomputed": train_value,
                "val_recomputed": val_value,
                "best_val_logged": ckpt.get("best_val"),
            }
        )

    if save_csv is not None:
        save_csv = Path(save_csv)
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["epoch", "path", "train_recomputed", "val_recomputed", "best_val_logged"]
        with open(save_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return rows
