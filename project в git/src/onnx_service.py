import io
import logging
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image

LOGGER = logging.getLogger("ddpm_web")


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> np.ndarray:
    return np.linspace(beta_start, beta_end, timesteps, dtype=np.float32)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> np.ndarray:
    steps = timesteps + 1
    x = np.linspace(0, timesteps, steps, dtype=np.float32)
    alphas_cumprod = np.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, 1e-4, 0.999).astype(np.float32)


def get_beta_schedule(name: str, timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> np.ndarray:
    name = str(name).lower()
    if name == "linear":
        return linear_beta_schedule(timesteps, beta_start, beta_end)
    if name == "cosine":
        return cosine_beta_schedule(timesteps)
    raise ValueError(f"Unknown beta schedule: {name}")


class DiffusionSchedule:
    def __init__(self, timesteps: int, schedule: str, beta_start: float = 1e-4, beta_end: float = 0.02):
        self.timesteps = int(timesteps)
        self.schedule = schedule
        self.betas = get_beta_schedule(schedule, self.timesteps, beta_start, beta_end)
        self.alphas = (1.0 - self.betas).astype(np.float32)
        self.alphas_cumprod = np.cumprod(self.alphas).astype(np.float32)
        self.alphas_cumprod_prev = np.concatenate(
            [np.array([1.0], dtype=np.float32), self.alphas_cumprod[:-1]]
        ).astype(np.float32)
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod).astype(np.float32)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod).astype(np.float32)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / np.clip(1.0 - self.alphas_cumprod, 1e-20, None)
        ).astype(np.float32)


def make_timesteps(num_steps: int, timesteps: int) -> list[int]:
    if num_steps <= 0:
        raise ValueError("steps must be > 0")
    if num_steps >= timesteps:
        return list(reversed(range(timesteps)))
    seq = np.linspace(0, timesteps - 1, num_steps)
    seq = np.unique(np.round(seq).astype(int))
    return list(reversed(seq.tolist()))


def tensor_to_uint8_images(x: np.ndarray) -> np.ndarray:
    # x: [N,C,H,W] in [-1,1]
    x = np.clip(x, -1.0, 1.0)
    x = (x + 1.0) / 2.0
    x = (x * 255.0).round().astype(np.uint8)
    if x.shape[1] == 1:
        return x[:, 0]
    return np.transpose(x, (0, 2, 3, 1))


def images_to_png_base64_grid(images_uint8: np.ndarray, nrow: int = 4, scale: int = 8) -> str:
    # images_uint8: [N,H,W,C] or [N,H,W]
    if images_uint8.ndim == 3:
        images_uint8 = images_uint8[..., None]
    n, h, w, c = images_uint8.shape
    nrow = max(1, min(nrow, n))
    ncol = int(math.ceil(n / nrow))
    canvas = np.zeros((ncol * h, nrow * w, c), dtype=np.uint8)
    for idx, img in enumerate(images_uint8):
        r = idx // nrow
        col = idx % nrow
        canvas[r * h:(r + 1) * h, col * w:(col + 1) * w] = img
    if c == 1:
        pil = Image.fromarray(canvas[:, :, 0], mode="L")
    else:
        pil = Image.fromarray(canvas, mode="RGB")
    if scale > 1:
        pil = pil.resize((pil.width * scale, pil.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    import base64

    return base64.b64encode(buf.getvalue()).decode("ascii")


class ONNXDiffusionService:
    def __init__(self, onnx_path: str, config_path: str, providers: list[str] | None = None):
        self.onnx_path = str(onnx_path)
        self.config_path = str(config_path)
        self.config = load_config(config_path)
        self.providers = providers or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.onnx_path, providers=self.providers)
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name

        self.img_size = int(self.config.get("img_size", 32))
        self.img_channels = int(self.config.get("img_channels", 3))
        self.num_classes = int(self.config.get("num_classes", 0))
        self.class_ids = list(self.config.get("classes", []))
        self.class_names = self.config.get("class_names") or self._default_class_names()
        self.null_id = self.num_classes  # reserved for CFG
        self.conditional = self.num_classes > 0
        self.diffusion = DiffusionSchedule(
            timesteps=int(self.config.get("timesteps", 1000)),
            schedule=self.config.get("schedule", "linear"),
            beta_start=float(self.config.get("beta_start", 1e-4)),
            beta_end=float(self.config.get("beta_end", 0.02)),
        )
        self.model_version = Path(self.onnx_path).stem

    def _default_class_names(self):
        cifar10 = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
        if self.class_ids and all(0 <= i < len(cifar10) for i in self.class_ids):
            return [cifar10[i] for i in self.class_ids]
        return [f"class_{i}" for i in range(self.num_classes)]

    def model_info(self) -> dict:
        return {
            "model_path": self.onnx_path,
            "model_version": self.model_version,
            "providers": self.session.get_providers(),
            "inputs": [
                {"name": i.name, "shape": i.shape, "type": i.type} for i in self.session.get_inputs()
            ],
            "outputs": [
                {"name": o.name, "shape": o.shape, "type": o.type} for o in self.session.get_outputs()
            ],
            "img_size": self.img_size,
            "img_channels": self.img_channels,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "class_ids_original": self.class_ids,
            "timesteps": self.diffusion.timesteps,
            "schedule": self.diffusion.schedule,
            "conditional": self.conditional,
        }

    def _build_feed(self, x: np.ndarray, t: np.ndarray, y: np.ndarray | None) -> dict:
        x_np = x.astype(np.float32)
        t_np = t.astype(np.int64)
        if y is None:
            y_np = np.zeros((x_np.shape[0],), dtype=np.int64)
        else:
            y_np = y.astype(np.int64)
        if "x" in self.input_names and "t" in self.input_names:
            feed = {"x": x_np, "t": t_np}
            if "y" in self.input_names:
                feed["y"] = y_np
            elif len(self.input_names) == 3:
                feed[self.input_names[2]] = y_np
            return feed
        if len(self.input_names) == 3:
            return {self.input_names[0]: x_np, self.input_names[1]: t_np, self.input_names[2]: y_np}
        raise RuntimeError(f"Unexpected ONNX inputs: {self.input_names}")

    def _predict_eps(self, x: np.ndarray, t: np.ndarray, y: np.ndarray | None, guidance: float) -> np.ndarray:
        if not self.conditional:
            feed = self._build_feed(x, t, y)
            return np.asarray(self.session.run([self.output_name], feed)[0], dtype=np.float32)
        if y is None or guidance == 1.0:
            y_use = y if y is not None else np.full((x.shape[0],), self.null_id, dtype=np.int64)
            feed = self._build_feed(x, t, y_use)
            return np.asarray(self.session.run([self.output_name], feed)[0], dtype=np.float32)

        y_uncond = np.full((x.shape[0],), self.null_id, dtype=np.int64)
        eps_uncond = np.asarray(self.session.run([self.output_name], self._build_feed(x, t, y_uncond))[0], dtype=np.float32)
        eps_cond = np.asarray(self.session.run([self.output_name], self._build_feed(x, t, y))[0], dtype=np.float32)
        return eps_uncond + float(guidance) * (eps_cond - eps_uncond)

    def _resolve_labels(self, n: int, class_label: str | int | None) -> np.ndarray | None:
        if not self.conditional:
            return None
        if class_label is None or (isinstance(class_label, str) and class_label.lower() in {"all", "mixed", "random"}):
            # balanced mix over known classes
            labels = np.arange(n, dtype=np.int64) % self.num_classes
            return labels
        if isinstance(class_label, int):
            idx = class_label
        else:
            name = class_label.strip().lower()
            if name not in [c.lower() for c in self.class_names]:
                raise ValueError(f"Unknown class '{class_label}'. Allowed: {self.class_names} or 'all'")
            idx = [c.lower() for c in self.class_names].index(name)
        if idx < 0 or idx >= self.num_classes:
            raise ValueError(f"class index out of range: {idx}")
        return np.full((n,), idx, dtype=np.int64)

    def _ddpm_sample(self, shape, seed: int | None, y: np.ndarray | None, guidance: float) -> np.ndarray:
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(shape).astype(np.float32)
        for i in reversed(range(self.diffusion.timesteps)):
            t = np.full((shape[0],), i, dtype=np.int64)
            eps = self._predict_eps(x, t, y, guidance)
            beta_t = self.diffusion.betas[i]
            alpha_t = self.diffusion.alphas[i]
            alpha_bar_t = self.diffusion.alphas_cumprod[i]
            alpha_bar_prev = self.diffusion.alphas_cumprod[i - 1] if i > 0 else np.float32(1.0)
            x0_pred = (x - np.sqrt(1.0 - alpha_bar_t) * eps) / np.sqrt(alpha_bar_t)
            x0_pred = np.clip(x0_pred, -1.0, 1.0)
            mean = (
                np.sqrt(alpha_bar_prev) * (beta_t / (1.0 - alpha_bar_t)) * x0_pred
                + np.sqrt(alpha_t) * ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)) * x
            )
            if i > 0:
                noise = rng.standard_normal(shape).astype(np.float32)
                sigma = math.sqrt(float(self.diffusion.posterior_variance[i]))
                x = mean + sigma * noise
            else:
                x = mean
        return x

    def _ddim_sample(self, shape, steps: int, eta: float, seed: int | None, y: np.ndarray | None, guidance: float) -> np.ndarray:
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(shape).astype(np.float32)
        seq = make_timesteps(steps, self.diffusion.timesteps)
        seq_next = seq[1:] + [-1]
        for i, j in zip(seq, seq_next):
            t = np.full((shape[0],), i, dtype=np.int64)
            eps = self._predict_eps(x, t, y, guidance)
            alpha_bar_t = self.diffusion.alphas_cumprod[i]
            alpha_bar_prev = self.diffusion.alphas_cumprod[j] if j >= 0 else np.float32(1.0)
            x0_pred = (x - np.sqrt(1.0 - alpha_bar_t) * eps) / np.sqrt(alpha_bar_t)
            x0_pred = np.clip(x0_pred, -1.0, 1.0)
            sigma = eta * math.sqrt(
                float((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t) * (1.0 - alpha_bar_t / alpha_bar_prev))
            )
            dir_xt = np.sqrt(max(0.0, float(1.0 - alpha_bar_prev - sigma**2))) * eps
            if j >= 0 and eta > 0:
                noise = rng.standard_normal(shape).astype(np.float32)
                x = np.sqrt(alpha_bar_prev) * x0_pred + dir_xt + sigma * noise
            else:
                x = np.sqrt(alpha_bar_prev) * x0_pred + dir_xt
        return np.clip(x, -1.0, 1.0)

    def generate(
        self,
        *,
        sampler: str = "ddim",
        steps: int = 50,
        n_images: int = 8,
        seed: int | None = 42,
        class_label: str | int | None = "all",
        guidance: float = 3.0,
        eta: float = 0.0,
    ) -> dict:
        sampler = str(sampler).lower().strip()
        if sampler not in {"ddim", "ddpm"}:
            raise ValueError("sampler must be 'ddim' or 'ddpm'")
        n_images = int(n_images)
        if n_images < 1 or n_images > 16:
            raise ValueError("n_images must be between 1 and 16")
        if sampler == "ddim":
            steps = int(steps)
            if steps < 1 or steps > self.diffusion.timesteps:
                raise ValueError(f"steps must be between 1 and {self.diffusion.timesteps}")
        eta = float(eta)
        if eta < 0.0 or eta > 1.0:
            raise ValueError("eta must be between 0 and 1")
        guidance = float(guidance)
        if guidance < 0.0 or guidance > 20.0:
            raise ValueError("guidance must be between 0 and 20")
        if seed is not None:
            seed = int(seed)
            if seed < 0 or seed > 2**31 - 1:
                raise ValueError("seed must be between 0 and 2^31-1")

        y = self._resolve_labels(n_images, class_label)
        shape = (n_images, self.img_channels, self.img_size, self.img_size)

        t0 = time.perf_counter()
        if sampler == "ddpm":
            images = self._ddpm_sample(shape, seed=seed, y=y, guidance=guidance)
            used_steps = self.diffusion.timesteps
            eta = 1.0
        else:
            images = self._ddim_sample(shape, steps=steps, eta=eta, seed=seed, y=y, guidance=guidance)
            used_steps = steps
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        images_uint8 = tensor_to_uint8_images(images)
        grid_png_base64 = images_to_png_base64_grid(images_uint8, nrow=min(4, n_images), scale=8)

        labels_out = y.tolist() if y is not None else None
        label_names = None
        if labels_out is not None:
            label_names = [self.class_names[i] if i < len(self.class_names) else str(i) for i in labels_out]

        return {
            "model_version": self.model_version,
            "sampler": sampler,
            "steps": used_steps,
            "eta": eta,
            "guidance": guidance,
            "seed": seed,
            "n_images": n_images,
            "class_label": class_label,
            "resolved_labels": labels_out,
            "resolved_label_names": label_names,
            "inference_time_ms": round(elapsed_ms, 2),
            "image_grid_png_base64": grid_png_base64,
        }
