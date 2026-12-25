import argparse
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml
from PIL import Image
from torchvision.utils import make_grid, save_image

from .diffusion import GaussianDiffusion
from .evaluate import balanced_class_ids
from .sampling import _make_timesteps
from .utils import ensure_dir, set_seed, tensor_to_uint8_images


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_feed(input_names, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None) -> dict:
    x_np = x.detach().cpu().numpy().astype(np.float32)
    t_np = t.detach().cpu().numpy().astype(np.int64)
    if y is None:
        y_np = np.zeros((x_np.shape[0],), dtype=np.int64)
    else:
        y_np = y.detach().cpu().numpy().astype(np.int64)

    if "x" in input_names and "t" in input_names:
        feed = {"x": x_np, "t": t_np}
        if "y" in input_names:
            feed["y"] = y_np
        elif len(input_names) == 3:
            feed[input_names[2]] = y_np
        return feed
    if len(input_names) == 3:
        return {input_names[0]: x_np, input_names[1]: t_np, input_names[2]: y_np}
    raise RuntimeError(f"Unexpected ONNX inputs: {input_names}")


class ONNXUNet:
    def __init__(self, onnx_path: str, providers=None):
        if providers is None:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        feed = build_feed(self.input_names, x, t, y)
        eps = self.session.run([self.output_name], feed)[0]
        return torch.from_numpy(np.asarray(eps, dtype=np.float32)).to(device=x.device, dtype=x.dtype)


def predict_eps(
    model: ONNXUNet,
    x: torch.Tensor,
    t: torch.Tensor,
    y: torch.Tensor | None,
    guidance: float,
    conditional: bool,
    null_id: int,
) -> torch.Tensor:
    if not conditional:
        return model(x, t, y)
    if y is None or guidance == 1.0:
        y_null = torch.full((x.size(0),), null_id, dtype=torch.long, device=x.device)
        return model(x, t, y if y is not None else y_null)
    y_uncond = torch.full((x.size(0),), null_id, dtype=torch.long, device=x.device)
    eps_uncond = model(x, t, y_uncond)
    eps_cond = model(x, t, y)
    return eps_uncond + guidance * (eps_cond - eps_uncond)


@torch.no_grad()
def ddpm_sample_onnx(
    model: ONNXUNet,
    diffusion: GaussianDiffusion,
    shape,
    device="cpu",
    seed: int | None = None,
    y: torch.Tensor | None = None,
    guidance: float = 1.0,
    conditional: bool = False,
    null_id: int = 0,
):
    device = torch.device(device)
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(shape, device=device, generator=generator)
    else:
        generator = None
        x = torch.randn(shape, device=device)

    for i in reversed(range(diffusion.timesteps)):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        eps = predict_eps(model, x, t, y, guidance, conditional, null_id)
        beta_t = diffusion.betas[i].to(device)
        alpha_t = diffusion.alphas[i].to(device)
        alpha_bar_t = diffusion.alphas_cumprod[i].to(device)
        alpha_bar_prev = (
            diffusion.alphas_cumprod[i - 1].to(device)
            if i > 0
            else torch.tensor(1.0, device=device, dtype=alpha_bar_t.dtype)
        )
        x0_pred = (x - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)
        x0_pred = x0_pred.clamp(-1, 1)
        mean = (
            torch.sqrt(alpha_bar_prev) * (beta_t / (1.0 - alpha_bar_t)) * x0_pred
            + torch.sqrt(alpha_t) * ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)) * x
        )
        if i > 0:
            if generator is None:
                noise = torch.randn_like(x)
            else:
                noise = torch.randn(x.shape, device=device, generator=generator)
            sigma = torch.sqrt(diffusion.posterior_variance[i].to(device))
            x = mean + sigma * noise
        else:
            x = mean
    return x


@torch.no_grad()
def ddim_sample_onnx(
    model: ONNXUNet,
    diffusion: GaussianDiffusion,
    shape,
    device="cpu",
    steps: int = 200,
    eta: float = 0.0,
    seed: int | None = None,
    y: torch.Tensor | None = None,
    guidance: float = 1.0,
    conditional: bool = False,
    null_id: int = 0,
):
    if steps <= 0:
        raise ValueError("steps must be > 0")
    device = torch.device(device)
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(shape, device=device, generator=generator)
    else:
        generator = None
        x = torch.randn(shape, device=device)

    seq = _make_timesteps(steps, diffusion.timesteps)
    seq_next = seq[1:] + [-1]
    for i, j in zip(seq, seq_next):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        eps = predict_eps(model, x, t, y, guidance, conditional, null_id)
        alpha_bar_t = diffusion.alphas_cumprod[i].to(device)
        alpha_bar_prev = (
            diffusion.alphas_cumprod[j].to(device)
            if j >= 0
            else torch.tensor(1.0, device=device, dtype=torch.float32)
        )
        x0_pred = (x - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)
        x0_pred = x0_pred.clamp(-1, 1)
        sigma = eta * torch.sqrt(
            (1.0 - alpha_bar_prev)
            / (1.0 - alpha_bar_t)
            * (1.0 - alpha_bar_t / alpha_bar_prev)
        )
        dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma**2, min=0.0)) * eps
        if j >= 0 and eta > 0:
            if generator is None:
                noise = torch.randn_like(x)
            else:
                noise = torch.randn(x.shape, device=device, generator=generator)
            x = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt + sigma * noise
        else:
            x = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt
    return x.clamp(-1, 1)


@torch.no_grad()
def sample_onnx(
    onnx_model: ONNXUNet,
    diffusion: GaussianDiffusion,
    n: int,
    img_channels: int,
    img_size: int,
    sampler: str = "ddim",
    steps: int = 200,
    eta: float = 0.0,
    seed: int | None = 42,
    device: str = "cpu",
    y: torch.Tensor | None = None,
    guidance: float = 1.0,
    conditional: bool = False,
    null_id: int = 0,
):
    shape = (n, img_channels, img_size, img_size)
    sampler = sampler.lower()
    if sampler == "ddpm":
        return ddpm_sample_onnx(
            onnx_model,
            diffusion,
            shape,
            device=device,
            seed=seed,
            y=y,
            guidance=guidance,
            conditional=conditional,
            null_id=null_id,
        )
    if sampler == "ddim":
        return ddim_sample_onnx(
            onnx_model,
            diffusion,
            shape,
            device=device,
            steps=steps,
            eta=eta,
            seed=seed,
            y=y,
            guidance=guidance,
            conditional=conditional,
            null_id=null_id,
        )
    raise ValueError(f"Unknown sampler: {sampler}")


def tensor_to_pil_images(x: torch.Tensor):
    images = []
    for array in tensor_to_uint8_images(x):
        if array.ndim == 2:
            images.append(Image.fromarray(array, mode="L"))
        else:
            images.append(Image.fromarray(array, mode="RGB"))
    return images


def pil_to_base64_png(img: Image.Image) -> str:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def resolve_class_ids(raw: str | None, n: int, num_classes: int):
    if num_classes <= 0:
        return None
    if not raw:
        return balanced_class_ids(n, num_classes)
    ids = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if len(ids) == 1:
        ids = ids * n
    if len(ids) != n:
        raise SystemExit(f"class_ids length {len(ids)} != n {n}")
    if any(item < 0 or item >= num_classes for item in ids):
        raise SystemExit(f"class_ids must be in 0..{num_classes - 1}")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate images through ONNX Runtime")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--out", type=str, default="./runs/exp3/eval/onnx_ddim200")
    parser.add_argument("--sampler", type=str, default="ddim", choices=["ddpm", "ddim"])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--class-ids", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    device = torch.device("cpu")
    img_size = int(cfg.get("img_size", 32))
    img_channels = int(cfg.get("img_channels", 3))
    num_classes = int(cfg.get("num_classes", 0))
    conditional = num_classes > 0
    guidance = args.guidance if conditional else 1.0

    diffusion = GaussianDiffusion(
        timesteps=int(cfg.get("timesteps", 1000)),
        schedule=cfg.get("schedule", "linear"),
        beta_start=float(cfg.get("beta_start", 1e-4)),
        beta_end=float(cfg.get("beta_end", 0.02)),
        device=device,
    )
    onnx_model = ONNXUNet(args.onnx, providers=["CPUExecutionProvider"])
    out_dir = ensure_dir(args.out)
    for old in out_dir.glob("*.png"):
        old.unlink()
    for old in out_dir.glob("*.json"):
        old.unlink()

    image_dir = out_dir / f"{args.sampler}_{args.steps}_seed{args.seed}"
    image_dir.mkdir(parents=True, exist_ok=True)
    class_ids = resolve_class_ids(args.class_ids, args.n, num_classes)
    if class_ids is not None:
        class_counts = {str(index): class_ids.count(index) for index in sorted(set(class_ids))}
    else:
        class_counts = {}

    collected = []
    started = time.perf_counter()
    for start in range(0, args.n, args.batch_size):
        batch = min(args.batch_size, args.n - start)
        batch_class_ids = class_ids[start:start + batch] if class_ids is not None else None
        y = (
            torch.as_tensor(batch_class_ids, dtype=torch.long, device=device)
            if batch_class_ids is not None
            else None
        )
        images = sample_onnx(
            onnx_model,
            diffusion,
            n=batch,
            img_channels=img_channels,
            img_size=img_size,
            sampler=args.sampler,
            steps=args.steps,
            eta=args.eta,
            seed=args.seed + start,
            device=device,
            y=y,
            guidance=guidance,
            conditional=conditional,
            null_id=num_classes,
        )
        collected.append(images.cpu())
    elapsed = time.perf_counter() - started
    images_all = torch.cat(collected, dim=0)

    nrow = int(np.ceil(np.sqrt(args.n)))
    grid = make_grid((images_all.clamp(-1, 1) + 1) / 2.0, nrow=nrow)
    grid_path = out_dir / f"grid_{args.sampler}_{args.steps}.png"
    save_image(grid, str(grid_path))
    for index, image in enumerate(tensor_to_pil_images(images_all)):
        image.save(image_dir / f"{index:05d}.png")

    metadata = {
        "config": args.config,
        "onnx": args.onnx,
        "sampler": args.sampler,
        "steps": args.steps,
        "eta": args.eta,
        "n": args.n,
        "seed": args.seed,
        "guidance": guidance,
        "num_classes": num_classes,
        "classes": cfg.get("classes"),
        "class_ids": class_counts,
        "batch_size": args.batch_size,
        "seconds": elapsed,
        "seconds_per_image": elapsed / max(args.n, 1),
    }
    metadata_path = out_dir / f"metadata_{args.sampler}_{args.steps}.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved grid: {grid_path}")
    print(f"Saved {len(images_all)} images: {image_dir}")
    print(f"Metadata: {metadata_path}")
    print(f"Sampler={args.sampler}, steps={args.steps}, seed={args.seed}, guidance={guidance}")
    print(f"Total time: {elapsed:.3f}s, per image: {elapsed / max(args.n, 1):.3f}s")


if __name__ == "__main__":
    main()
