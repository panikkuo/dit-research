import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import math
    import csv
    import copy
    import random

    from pathlib import Path

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from torch.utils.data import Dataset, DataLoader
    from safetensors.torch import load_file

    from diffusers import AutoencoderKL
    from torchvision import transforms

    import matplotlib.pyplot as plt

    return AutoencoderKL, F, Path, math, nn, plt, torch


@app.cell
def _(F, nn):
    class Attention(nn.Module):
        def __init__(self, dim, num_heads):
            super().__init__()

            self.num_heads = num_heads
            self.head_dim = dim // num_heads

            self.qkv = nn.Linear(dim, 3 * dim)
            self.proj = nn.Linear(dim, dim)

        def forward(self, x):
            B, N, D = x.shape

            qkv = self.qkv(x)
            qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)

            q, k, v = qkv.unbind(0)

            x = F.scaled_dot_product_attention(q, k, v)

            x = x.transpose(1, 2).reshape(B, N, D)
            return self.proj(x)


    class DiTBlock(nn.Module):
        def __init__(self, dim, num_heads, mlp_ratio=4.0):
            super().__init__()

            self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.attn = Attention(dim, num_heads)

            self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

            hidden_dim = int(dim * mlp_ratio)

            self.mlp = nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(hidden_dim, dim),
            )

            self.adaLN = nn.Sequential(
                nn.SiLU(),
                nn.Linear(dim, 6 * dim),
            )

            nn.init.zeros_(self.adaLN[1].weight)
            nn.init.zeros_(self.adaLN[1].bias)

        def forward(self, x, c):
            shift1, scale1, gate1, shift2, scale2, gate2 = (self.adaLN(c).chunk(6, dim=-1))

            def modulate(x, shift, scale):
                return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

            x = x + gate1.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift1, scale1))
            x = x + gate2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift2, scale2))

            return x

    return (DiTBlock,)


@app.cell
def _(DiTBlock, math, nn, torch):
    class TimestepEmbedder(nn.Module):
        def __init__(self, dim=384, frequency_dim=256):
            super().__init__()
            self.frequency_dim = frequency_dim

            self.mlp = nn.Sequential(
                nn.Linear(frequency_dim, dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )

        def forward(self, t):
            half = self.frequency_dim // 2

            freqs = torch.exp(
                -math.log(10000)
                * torch.arange(half, device=t.device, dtype=torch.float32)
                / half
            )

            args = t.float()[:, None] * freqs[None, :]

            emb = torch.cat(
                [torch.cos(args), torch.sin(args)],
                dim=-1,
            )

            return self.mlp(emb)


    def positional_embedding(grid_size, dim):
        y, x = torch.meshgrid(
            torch.arange(grid_size),
            torch.arange(grid_size),
            indexing="ij",
        )

        def encode(pos):
            half = dim // 4

            freqs = torch.exp(-math.log(10000) * torch.arange(half).float() / half)

            args = pos.reshape(-1, 1).float() * freqs[None, :]

            return torch.cat(
                [torch.sin(args), torch.cos(args)],
                dim=1,
            )

        return torch.cat(
            [encode(y), encode(x)],
            dim=1,
        ).unsqueeze(0)


    class FinalLayer(nn.Module):
        def __init__(self, dim=384, patch_size=2, channels=4):
            super().__init__()

            self.norm = nn.LayerNorm(
                dim, elementwise_affine=False, eps=1e-6
            )

            self.adaLN = nn.Sequential(
                nn.SiLU(),
                nn.Linear(dim, 2 * dim),
            )

            self.linear = nn.Linear(dim, patch_size * patch_size * channels)

        def forward(self, x, c):
            shift, scale = self.adaLN(c).chunk(2, dim=-1)

            x = self.norm(x)
            x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

            return self.linear(x)


    class DiT(nn.Module):
        def __init__(self, latent_size=32, patch_size=2, channels=4, dim=384, depth=11, heads=6):
            super().__init__()

            self.latent_size = latent_size
            self.patch_size = patch_size
            self.channels = channels

            self.patch_embed = nn.Conv2d(
                channels,
                dim,
                kernel_size=patch_size,
                stride=patch_size,
            )

            self.t_embed = TimestepEmbedder(dim)

            grid_size = latent_size // patch_size

            self.register_buffer(
                "pos_embed",
                positional_embedding(grid_size, dim),
                persistent=False,
            )

            self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])

            self.final_layer = FinalLayer(dim, patch_size, channels)
            self.initialize_weights()

        def initialize_weights(self):
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)

            nn.init.xavier_uniform_(self.patch_embed.weight.flatten(1))
            nn.init.zeros_(self.patch_embed.bias)

            for layer in (self.t_embed.mlp[0], self.t_embed.mlp[2]):
                nn.init.normal_(layer.weight, std=0.02)

            for block in self.blocks:
                nn.init.zeros_(block.adaLN[-1].weight)
                nn.init.zeros_(block.adaLN[-1].bias)

            nn.init.zeros_(self.final_layer.adaLN[-1].weight)
            nn.init.zeros_(self.final_layer.adaLN[-1].bias)

            nn.init.zeros_(self.final_layer.linear.weight)
            nn.init.zeros_(self.final_layer.linear.bias)

        def forward(self, x, t):
            b = x.shape[0]

            x = self.patch_embed(x)
            x = x.flatten(2).transpose(1, 2)

            x = x + self.pos_embed

            c = self.t_embed(t)

            for block in self.blocks:
                x = block(x, c)

            x = self.final_layer(x, c)

            h = w = self.latent_size // self.patch_size
            p = self.patch_size

            x = x.reshape(b, h, w, p, p, self.channels)

            x = x.permute(0, 5, 1, 3, 2, 4)

            return x.reshape(b, self.channels, h * p, w * p)

    return (DiT,)


@app.cell
def _():
    PathToModel = 'models/checkpoint_300.pt'
    return (PathToModel,)


@app.cell
def _(PathToModel, torch):
    model = torch.load(
        PathToModel,
        map_location="cpu",
        weights_only=False,
    )

    print(model.keys())
    print("Epoch:", model["epoch"])
    print("EMA parameters:", len(model["ema"]))
    return (model,)


@app.cell
def _(DiT, model):
    dit = DiT(
        latent_size=32,
        patch_size=2,
        channels=4,
        dim=384,
        depth=11,
        heads=6,
    )

    dit.load_state_dict(model["ema"], strict=True)
    dit = dit.to("cuda").eval()
    return (dit,)


@app.cell
def _(dit):
    dit
    return


@app.cell
def _(math, torch):
    @torch.inference_mode()
    def generate(dit, batch_size=4, seed=42):
        device = next(dit.parameters()).device

        T = 1000
        s = 0.008

        t = torch.linspace(0, T, T + 1, dtype=torch.float64)

        alpha_bar_fn = torch.cos(
            ((t / T + s) / (1 + s)) * math.pi / 2
        ) ** 2

        alpha_bar_fn = alpha_bar_fn / alpha_bar_fn[0]

        betas = (
            1 - alpha_bar_fn[1:] / alpha_bar_fn[:-1]
        ).clamp(max=0.999).float().to(device)

        alphas = 1 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        generator = torch.Generator(device=device).manual_seed(seed)

        x = torch.randn(
            batch_size, 4, 32, 32,
            device=device,
            generator=generator,
        )

        dit.eval()

        for timestep in range(998, -1, -1):
            t_batch = torch.full(
                (batch_size,),
                timestep,
                device=device,
                dtype=torch.long,
            )

            eps = dit(x, t_batch).float()

            alpha_t = alphas[timestep]
            alpha_bar_t = alpha_bar[timestep]
            beta_t = betas[timestep]

            mean = (
                x - beta_t / torch.sqrt(1 - alpha_bar_t) * eps
            ) / torch.sqrt(alpha_t)

            if timestep > 0:
                alpha_bar_prev = alpha_bar[timestep - 1]

                variance = (
                    beta_t
                    * (1 - alpha_bar_prev)
                    / (1 - alpha_bar_t)
                )

                noise = torch.randn(
                    x.shape,
                    device=device,
                    dtype=x.dtype,
                    generator=generator,
                )

                x = mean + torch.sqrt(variance) * noise
            else:
                x = mean

            if not torch.isfinite(x).all():
                raise RuntimeError(
                    f"Non-finite latents at timestep {timestep}"
                )

        return x

    return (generate,)


@app.cell
def _(dit, generate):
    latents = generate(dit, batch_size=4, seed=42)

    print("Shape:", latents.shape)
    print("Min:", latents.min().item())
    print("Max:", latents.max().item())
    print("Mean:", latents.mean().item())
    print("Std:", latents.std().item())
    return (latents,)


@app.cell
def _(Path):
    device = "cuda"
    DATA_DIR = Path("data/COVID-19_Radiography_Dataset/COVID/images")
    VAE_DIR = Path("VAE/sd-vae-ft-mse")
    return VAE_DIR, device


@app.cell
def _(AutoencoderKL, VAE_DIR, device):
    vae = AutoencoderKL.from_pretrained(VAE_DIR)
    vae = vae.to(device)
    vae.eval()

    for parameter in vae.parameters():
        parameter.requires_grad_(False)

    vae
    return (vae,)


@app.cell
def _(latents):
    print(latents[0, 0].shape)
    return


@app.cell
def _(latents, torch, vae):
    z = latents / 0.18215

    with torch.no_grad():
        reconstruction = vae.decode(z).sample

    reconstruction.shape
    return (reconstruction,)


@app.cell
def _(plt, reconstruction):
    image = reconstruction[0].detach().cpu()
    image = (image.clamp(-1, 1) + 1) / 2

    plt.imshow(image.permute(1, 2, 0))
    plt.axis("off")
    plt.show()
    return


@app.cell
def _():
    0
    return


if __name__ == "__main__":
    app.run()
