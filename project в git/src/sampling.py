import numpy as np
import torch


def _predict_eps(model, x, t, y=None, guidance: float = 1.0):
    """Предсказание шума, при необходимости с classifier-free guidance."""
    if y is None or guidance == 1.0 or getattr(model, "class_emb", None) is None:
        return model(x, t, y)
    eps_cond = model(x, t, y)
    eps_uncond = model(x, t, None)
    return eps_uncond + guidance * (eps_cond - eps_uncond)


@torch.no_grad()
def ddpm_sample(
    model, diffusion, shape, device, seed: int | None = None, y=None, guidance: float = 1.0
):
    if seed is not None:
        g = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(shape, device=device, generator=g)
    else:
        x = torch.randn(shape, device=device)

    model.eval()
    for i in reversed(range(diffusion.timesteps)):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        eps = _predict_eps(model, x, t, y, guidance)

        beta_t = diffusion.betas[i]
        alpha_t = diffusion.alphas[i]
        alpha_bar_t = diffusion.alphas_cumprod[i]
        alpha_bar_prev = (
            diffusion.alphas_cumprod[i - 1]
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
            noise = torch.randn_like(x) if seed is None else torch.randn(
                x.shape, device=device, generator=g
            )
            sigma = torch.sqrt(diffusion.posterior_variance[i])
            x = mean + sigma * noise
        else:
            x = mean
    return x


def _make_timesteps(num_steps: int, timesteps: int):
    if num_steps >= timesteps:
        return list(reversed(range(timesteps)))
    # Включаем оба конца (0 и T-1), чтобы DDIM стартовал с полного шума.
    seq = np.linspace(0, timesteps - 1, num_steps)
    seq = np.unique(np.round(seq).astype(int))
    return list(reversed(seq.tolist()))


@torch.no_grad()
def ddim_sample(
    model,
    diffusion,
    shape,
    device,
    steps: int = 50,
    eta: float = 0.0,
    seed: int | None = None,
    y=None,
    guidance: float = 1.0,
):
    if steps <= 0:
        raise ValueError("steps must be > 0")
    if seed is not None:
        g = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(shape, device=device, generator=g)
    else:
        g = None
        x = torch.randn(shape, device=device)

    model.eval()
    seq = _make_timesteps(steps, diffusion.timesteps)
    seq_next = seq[1:] + [-1]

    for i, j in zip(seq, seq_next):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        eps = _predict_eps(model, x, t, y, guidance)

        alpha_bar_t = diffusion.alphas_cumprod[i]
        alpha_bar_prev = (
            diffusion.alphas_cumprod[j]
            if j >= 0
            else torch.tensor(1.0, device=device)
        )

        x0_pred = (x - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)
        x0_pred = x0_pred.clamp(-1, 1)

        sigma = eta * torch.sqrt(
            (1 - alpha_bar_prev)
            / (1 - alpha_bar_t)
            * (1 - alpha_bar_t / alpha_bar_prev)
        )
        dir_xt = torch.sqrt(torch.clamp(1 - alpha_bar_prev - sigma**2, min=0.0)) * eps

        if j >= 0 and eta > 0:
            noise = torch.randn_like(x) if g is None else torch.randn(
                x.shape, device=device, generator=g
            )
            x = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt + sigma * noise
        else:
            x = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt

    return x.clamp(-1, 1)


@torch.no_grad()
def sample_images(
    model,
    diffusion,
    n: int,
    img_channels: int,
    img_size: int,
    device,
    sampler: str = "ddim",
    steps: int = 50,
    eta: float = 0.0,
    seed: int | None = None,
    class_ids=None,
    guidance: float = 1.0,
):
    shape = (n, img_channels, img_size, img_size)
    y = None
    if class_ids is not None:
        if isinstance(class_ids, torch.Tensor):
            y = class_ids.to(device=device, dtype=torch.long)
        else:
            y = torch.as_tensor(list(class_ids), device=device, dtype=torch.long)
        if y.numel() == 1:
            y = y.expand(n)
        if y.numel() != n:
            raise ValueError(f"class_ids length {y.numel()} != n {n}")
    sampler = sampler.lower()
    if sampler == "ddpm":
        return ddpm_sample(model, diffusion, shape, device, seed=seed, y=y, guidance=guidance)
    if sampler == "ddim":
        return ddim_sample(
            model, diffusion, shape, device, steps=steps, eta=eta, seed=seed,
            y=y, guidance=guidance,
        )
    raise ValueError(f"Unknown sampler: {sampler}")
