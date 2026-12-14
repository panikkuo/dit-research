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
see
        x = self.final_layer(x, c)

        h = w = self.latent_size // self.patch_size
        p = self.patch_size

        x = x.reshape(b, h, w, p, p, self.channels)

        x = x.permute(0, 5, 1, 3, 2, 4)

        return x.reshape(b, self.channels, h * p, w * p)