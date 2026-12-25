import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml

from .model import UNet


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(cfg: dict) -> UNet:
    return UNet(
        img_channels=int(cfg.get("img_channels", 3)),
        base_ch=int(cfg.get("base_ch", 64)),
        time_dim=int(cfg.get("time_dim", 256)),
        dropout=0.0,
        num_classes=int(cfg.get("num_classes", 0)),
        attn_8x8=bool(cfg.get("attn_8x8", False)),
    ).eval()


def load_weights(model: UNet, ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        if "ema" in ckpt and isinstance(ckpt["ema"], dict):
            model.load_state_dict(ckpt["ema"])
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            model.load_state_dict(ckpt["model"])
        else:
            model.load_state_dict(ckpt)
    else:
        model.load_state_dict(ckpt)


def build_feed(input_names, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> dict:
    x_np = x.detach().cpu().numpy().astype(np.float32)
    t_np = t.detach().cpu().numpy().astype(np.int64)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate PyTorch and ONNX Runtime equivalence")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--batches", type=str, default="1,4,8")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()

    cfg = load_config(args.config)
    img_size = int(cfg.get("img_size", 32))
    img_channels = int(cfg.get("img_channels", 3))
    timesteps = int(cfg.get("timesteps", 1000))
    num_classes = int(cfg.get("num_classes", 0))
    batches = [int(part.strip()) for part in args.batches.split(",") if part.strip()]

    model = build_model(cfg)
    load_weights(model, args.ckpt)
    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    input_names = [item.name for item in session.get_inputs()]
    output_name = session.get_outputs()[0].name

    print(f"ONNX inputs: {input_names}, output: {output_name}")
    print(f"ONNX size: {Path(args.onnx).stat().st_size / (1024 * 1024):.2f} MB")

    max_diff_global = 0.0
    mean_diff_global = 0.0
    for batch in batches:
        torch.manual_seed(1234 + batch)
        x = torch.randn(batch, img_channels, img_size, img_size, dtype=torch.float32)
        t = torch.randint(0, timesteps, (batch,), dtype=torch.long)
        for y_mode in ("class", "null"):
            if num_classes > 0 and y_mode == "class":
                y = torch.arange(batch, dtype=torch.long) % num_classes
            elif num_classes > 0:
                y = torch.full((batch,), num_classes, dtype=torch.long)
            else:
                y = torch.zeros(batch, dtype=torch.long)

            with torch.no_grad():
                y_pt = model(x, t, y if num_classes > 0 else None).cpu().numpy()
            y_ort = session.run([output_name], build_feed(input_names, x, t, y))[0]
            diff = np.abs(y_pt - y_ort)
            max_diff = float(diff.max())
            mean_diff = float(diff.mean())
            max_diff_global = max(max_diff_global, max_diff)
            mean_diff_global = max(mean_diff_global, mean_diff)
            print(f"Batch {batch}, {y_mode}: max abs diff = {max_diff:.8e}, mean = {mean_diff:.8e}")

    print(f"Global max abs diff: {max_diff_global:.8e}")
    print(f"Global mean abs diff: {mean_diff_global:.8e}")
    if max_diff_global > args.atol:
        raise SystemExit(f"FAIL: расхождение > {args.atol:g}")
    print(f"PASS: расхождение <= {args.atol:g}")

    batch = 1
    x = np.random.randn(batch, img_channels, img_size, img_size).astype(np.float32)
    t = np.array([timesteps // 2], dtype=np.int64)
    y = np.zeros(batch, dtype=np.int64)
    feed = build_feed(input_names, torch.from_numpy(x), torch.from_numpy(t), torch.from_numpy(y))
    for _ in range(args.warmup):
        session.run([output_name], feed)

    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        session.run([output_name], feed)
        times.append((time.perf_counter() - t0) * 1000.0)
    times = np.array(times)
    print(
        "Latency one U-Net step, batch=1, CPU (ms): "
        f"p50={np.percentile(times, 50):.3f} "
        f"p95={np.percentile(times, 95):.3f} "
        f"p99={np.percentile(times, 99):.3f} "
        f"mean={times.mean():.3f}"
    )


if __name__ == "__main__":
    main()
