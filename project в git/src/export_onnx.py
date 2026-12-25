import argparse
import inspect
from pathlib import Path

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


class ONNXUNetWrapper(torch.nn.Module):
    def __init__(self, model: UNet, conditional: bool):
        super().__init__()
        self.model = model
        self.conditional = conditional

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.conditional:
            return self.model(x, t, y)
        return self.model(x, t, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export conditional U-Net denoiser to ONNX")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out", type=str, default="models/unet_exp3.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    img_size = int(cfg.get("img_size", 32))
    img_channels = int(cfg.get("img_channels", 3))
    timesteps = int(cfg.get("timesteps", 1000))
    num_classes = int(cfg.get("num_classes", 0))
    conditional = num_classes > 0

    model = build_model(cfg)
    load_weights(model, args.ckpt)
    wrapped = ONNXUNetWrapper(model, conditional).eval()

    dummy_x = torch.randn(args.batch, img_channels, img_size, img_size, dtype=torch.float32)
    dummy_t = torch.randint(0, timesteps, (args.batch,), dtype=torch.long)
    dummy_y = torch.randint(0, num_classes if conditional else 1, (args.batch,), dtype=torch.long)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dynamic_axes = {
        "x": {0: "batch"},
        "t": {0: "batch"},
        "y": {0: "batch"},
        "eps": {0: "batch"},
    }

    export_kwargs = dict(
        input_names=["x", "t", "y"],
        output_names=["eps"],
        opset_version=args.opset,
        dynamic_axes=dynamic_axes,
        export_params=True,
        do_constant_folding=True,
        external_data=False,
        training=torch.onnx.TrainingMode.EVAL,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(wrapped, (dummy_x, dummy_t, dummy_y), str(out_path), **export_kwargs)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"ONNX saved: {out_path}")
    print(f"Opset: {args.opset}")
    print(f"Inputs: x{tuple(dummy_x.shape)}, t{tuple(dummy_t.shape)}, y{tuple(dummy_y.shape)}")
    print(f"Conditional: {conditional}, null class id: {num_classes}")
    print(f"Size: {size_mb:.2f} MB")
    print("Exported U-Net denoiser only; DDPM/DDIM sampling remains in Python.")


if __name__ == "__main__":
    main()
