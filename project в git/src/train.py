import argparse
import time

import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from .data import DEFAULT_CLASSES, get_dataloaders
from .diffusion import GaussianDiffusion
from .ema import EMA
from .model import UNet
from .sampling import sample_images
from .utils import (
    append_csv_row,
    count_parameters,
    ensure_dir,
    get_device,
    save_checkpoint,
    save_image_grid,
    set_seed,
)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_val_loss(model, diffusion, val_loader, device, num_classes: int = 0, t_grid_size: int = 8):
    """Стабильная оценка val loss: фиксированная сетка t вместо одного random t на батч."""
    was_training = model.training
    model.eval()
    t_grid = torch.linspace(0, diffusion.timesteps - 1, t_grid_size).long().to(device)
    losses = []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device) if num_classes > 0 else None
            b = x.size(0)
            idx_chunks = torch.chunk(torch.arange(b), min(t_grid_size, b))
            chunk_losses = []
            for k, idx in enumerate(idx_chunks):
                xb = x[idx]
                tb = torch.full(
                    (xb.size(0),), int(t_grid[k % t_grid_size]), device=device, dtype=torch.long
                )
                x_t, noise = diffusion.q_sample(xb, tb)
                yb = y[idx] if y is not None else None
                pred = model(x_t, tb, yb)
                chunk_losses.append(F.mse_loss(pred, noise).item())
            losses.append(sum(chunk_losses) / max(len(chunk_losses), 1))
    if was_training:
        model.train()
    return sum(losses) / max(len(losses), 1)


def main():
    parser = argparse.ArgumentParser(description="Train DDPM (Тема 17)")
    parser.add_argument("--config", type=str, required=True, help="Путь к YAML-конфигу")
    parser.add_argument("--resume", type=str, default=None, help="Путь к чекпоинту для продолжения")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = get_device()

    out_dir = ensure_dir(cfg.get("out_dir", "./runs/exp"))
    ckpt_dir = ensure_dir(out_dir / "checkpoints")
    fig_dir = ensure_dir(out_dir / "figures")
    log_csv_path = out_dir / "train_log.csv"

    loaders = get_dataloaders(
        dataset=cfg.get("dataset", "cifar10"),
        data_dir=cfg.get("data_dir", "./data"),
        img_size=int(cfg.get("img_size", 32)),
        batch_size=int(cfg.get("batch_size", 128)),
        num_workers=int(cfg.get("num_workers", 2)),
        seed=int(cfg.get("seed", 42)),
        classes=cfg.get("classes", DEFAULT_CLASSES),
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    img_channels = int(cfg.get("img_channels", loaders["img_channels"]))
    img_size = int(cfg.get("img_size", 32))

    diffusion = GaussianDiffusion(
        timesteps=int(cfg.get("timesteps", 1000)),
        schedule=cfg.get("schedule", "linear"),
        beta_start=float(cfg.get("beta_start", 1e-4)),
        beta_end=float(cfg.get("beta_end", 0.02)),
        device=device,
    )

    num_classes = int(cfg.get("num_classes", 0))
    if num_classes > 0:
        loader_num_classes = int(loaders.get("num_classes", num_classes))
        if loader_num_classes != num_classes:
            raise ValueError(
                f"config num_classes={num_classes}, но датасет даёт {loader_num_classes}. "
                "Проверьте список classes в конфиге."
            )
    conditional = num_classes > 0
    cond_dropout = float(cfg.get("cond_dropout", 0.0)) if conditional else 0.0

    model = UNet(
        img_channels=img_channels,
        base_ch=int(cfg.get("base_ch", 64)),
        time_dim=int(cfg.get("time_dim", 256)),
        dropout=float(cfg.get("dropout", 0.0)),
        num_classes=num_classes,
        attn_8x8=bool(cfg.get("attn_8x8", False)),
    ).to(device)

    print(f"Device: {device}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"Classes: {loaders['classes']} ({loaders['class_names']})")
    print(
        f"Conditional: {conditional}"
        + (f" (num_classes={num_classes}, cond_dropout={cond_dropout})" if conditional else "")
        + f", attn_8x8={bool(cfg.get('attn_8x8', False))}"
    )

    ema = EMA(model, decay=float(cfg.get("ema_decay", 0.999))).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 2e-4)),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
    )

    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch = 1
    best_val = float("inf")
    resumed_out_dir = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val = float(ckpt.get("best_val", best_val))
        resumed_out_dir = (ckpt.get("config") or {}).get("out_dir")
        print(f"Resumed from {args.resume}, start_epoch={start_epoch}")

    if bool(cfg.get("reset_best", False)) and resumed_out_dir != cfg.get("out_dir"):
        best_val = float("inf")
        print("Best validation loss reset for this run.")

    epochs = int(cfg.get("epochs", 150))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    sample_every = int(cfg.get("sample_every", 5))
    save_every = int(cfg.get("save_every", 5))
    snapshot_every = int(cfg.get("snapshot_every", 0))
    num_sample_images = int(cfg.get("num_sample_images", 16))
    seed = int(cfg.get("seed", 42))
    guidance_eval = float(cfg.get("guidance_eval", 3.0 if conditional else 1.0))
    sample_class_ids = (
        [i % num_classes for i in range(num_sample_images)] if conditional else None
    )

    lr_schedule = str(cfg.get("lr_schedule", "none")).lower()
    warmup_epochs = int(cfg.get("warmup_epochs", 0))
    scheduler = None
    if lr_schedule == "cosine":
        remaining_epochs = max(1, epochs - start_epoch + 1)
        eta_min = float(cfg.get("eta_min", 0.0))
        cosine_epochs = max(1, remaining_epochs - warmup_epochs)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_epochs, eta_min=eta_min
        )
        if warmup_epochs > 0 and start_epoch == 1:
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, total_iters=warmup_epochs
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
            )
            print(
                f"LR schedule: warmup {warmup_epochs} ep -> cosine {cosine_epochs} ep, "
                f"eta_min={eta_min:g}"
            )
        else:
            scheduler = cosine
            print(f"LR schedule: cosine, {remaining_epochs} epochs, eta_min={eta_min:g}")
    elif lr_schedule not in ("none", "constant", ""):
        raise ValueError(f"Unknown lr_schedule: {lr_schedule}")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        grad_accum = max(1, int(cfg.get("grad_accum", 1)))
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        optimizer.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(pbar):
            x = x.to(device)
            if conditional:
                y = y.to(device)
                if cond_dropout > 0:
                    drop = torch.rand(y.size(0), device=device) < cond_dropout
                    y = y.clone()
                    y[drop] = num_classes  # null-класс для CFG
            else:
                y = None
            t = torch.randint(0, diffusion.timesteps, (x.size(0),), device=device, dtype=torch.long)
            x_t, noise = diffusion.q_sample(x, t)

            with torch.cuda.amp.autocast(enabled=use_amp):
                pred = model(x_t, t, y)
                loss = F.mse_loss(pred, noise)

            scaler.scale(loss / grad_accum).backward()
            is_step = (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader)
            if is_step:
                if grad_clip and grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train = epoch_loss / max(len(train_loader), 1)
        avg_val = evaluate_val_loss(
            model, diffusion, val_loader, device, num_classes=num_classes
        )
        elapsed = time.time() - t0

        row = {
            "epoch": epoch,
            "train_loss": f"{avg_train:.6f}",
            "val_loss": f"{avg_val:.6f}",
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": f"{elapsed:.2f}",
        }
        print(f"Epoch {epoch}: train={avg_train:.4f} val={avg_val:.4f} time={elapsed:.1f}s")
        if cfg.get("log_csv", True):
            append_csv_row(log_csv_path, row)

        if epoch % save_every == 0 or epoch == epochs:
            save_checkpoint(
                ckpt_dir / "last.pt",
                model,
                optimizer,
                ema,
                epoch,
                {"best_val": best_val, "config": cfg},
            )
            save_checkpoint(
                ckpt_dir / "ema_last.pt",
                ema.shadow,
                None,
                None,
                epoch,
                {"best_val": best_val, "config": cfg},
            )
        if snapshot_every > 0 and (epoch % snapshot_every == 0 or epoch == epochs):
            save_checkpoint(
                ckpt_dir / f"ema_epoch_{epoch:04d}.pt",
                ema.shadow,
                None,
                None,
                epoch,
                {"best_val": best_val, "config": cfg},
            )
        if avg_val < best_val:
            best_val = avg_val
            save_checkpoint(
                ckpt_dir / "best.pt",
                model,
                optimizer,
                ema,
                epoch,
                {"best_val": best_val, "config": cfg},
            )
            save_checkpoint(
                ckpt_dir / "ema_best.pt",
                ema.shadow,
                None,
                None,
                epoch,
                {"best_val": best_val, "config": cfg},
            )

        if epoch % sample_every == 0 or epoch == 1 or epoch == epochs:
            samples = sample_images(
                ema.shadow,
                diffusion,
                n=num_sample_images,
                img_channels=img_channels,
                img_size=img_size,
                device=device,
                sampler="ddim",
                steps=50,
                eta=0.0,
                seed=seed,
                class_ids=sample_class_ids,
                guidance=guidance_eval,
            )
            save_image_grid(samples, fig_dir / f"samples_epoch_{epoch:04d}.png", nrow=4)

        if scheduler is not None:
            scheduler.step()

    for name, sampler, steps in [("ddpm_1000", "ddpm", 1000), ("ddim_50", "ddim", 50), ("ddim_20", "ddim", 20)]:
        samples = sample_images(
            ema.shadow,
            diffusion,
            n=num_sample_images,
            img_channels=img_channels,
            img_size=img_size,
            device=device,
            sampler=sampler,
            steps=steps,
            eta=0.0,
            seed=seed,
            class_ids=sample_class_ids,
            guidance=guidance_eval,
        )
        save_image_grid(samples, fig_dir / f"final_{name}.png", nrow=4)

    print(f"Done. Best val loss: {best_val:.6f}. Artifacts in: {out_dir}")


if __name__ == "__main__":
    main()
