import math

import numpy as np
import torch
import torch.nn as nn


def get_2d_sincos_pos_embed(embed_dim, grid_h_size, grid_w_size):
    grid_h = np.arange(grid_h_size, dtype=np.float32)
    grid_w = np.arange(grid_w_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_h_size, grid_w_size])
    return get_2d_sincos_pos_embed_from_grid(embed_dim, grid)


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000**omega)

    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    emb = np.concatenate([np.sin(out), np.cos(out)], axis=1)
    return emb


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.0):
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (
            img_size[0] // patch_size[0],
            img_size[1] // patch_size[1],
        )
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm1_a = nn.LayerNorm(dim)
        self.norm1_v = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=attn_drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.norm2_a = nn.LayerNorm(dim)
        self.norm2_v = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)

    def _select_norms(self, modality):
        if modality == "a":
            return self.norm1_a, self.norm2_a
        if modality == "v":
            return self.norm1_v, self.norm2_v
        return self.norm1, self.norm2

    def forward(self, x, modality=None):
        norm1, norm2 = self._select_norms(modality)
        attn_input = norm1(x)
        attn_input = attn_input.transpose(0, 1)
        attn_out, _ = self.attn(attn_input, attn_input, attn_input, need_weights=False)
        attn_out = attn_out.transpose(0, 1)
        x = x + self.drop_path(attn_out)
        x = x + self.drop_path(self.mlp(norm2(x)))
        return x


class SymmetricTransformerEncoder(nn.Module):
    def __init__(
        self,
        input_size,
        in_chans,
        out_dim=512,
        embed_dim=768,
        patch_size=16,
        depth=12,
        modality_specific_depth=11,
        num_heads=12,
        mlp_ratio=4.0,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        modality="a",
    ):
        super().__init__()
        if isinstance(input_size, int):
            input_size = (input_size, input_size)
        self.input_size = tuple(input_size)
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.out_dim = out_dim
        self.modality = modality

        self.patch_embed = PatchEmbed(
            img_size=self.input_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        self.num_patches = self.patch_embed.num_patches
        self.modality_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim), requires_grad=False)

        drop_path_values = torch.linspace(0.0, drop_path_rate, depth).tolist()
        self.blocks_specific = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=drop_path_values[i],
                )
                for i in range(modality_specific_depth)
            ]
        )
        self.blocks_shared = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=drop_path_values[i + modality_specific_depth],
                )
                for i in range(depth - modality_specific_depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, out_dim)

        self._initialize_weights()

    def _initialize_weights(self):
        grid_h, grid_w = self.patch_embed.grid_size
        pos_embed = get_2d_sincos_pos_embed(self.embed_dim, grid_h, grid_w)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.normal_(self.modality_token, std=0.02)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)

    def _reshape_input(self, x):
        if x.ndim == 3:
            if self.in_chans == 1:
                if x.shape[1:] == self.input_size:
                    x = x.unsqueeze(1)
                elif x.shape[1] == self.input_size[1] and x.shape[2] == self.input_size[0]:
                    x = x.transpose(1, 2).unsqueeze(1)
                else:
                    raise ValueError(
                        "Unexpected audio feature shape {} for input size {}".format(tuple(x.shape), self.input_size)
                    )
            else:
                raise ValueError("3D input is only supported for single-channel encoders.")
        elif x.ndim != 4:
            raise ValueError("Expected 3D or 4D input, got {}D.".format(x.ndim))

        if x.ndim == 4 and self.in_chans == 1:
            if x.shape[1] == self.in_chans and x.shape[2:] == self.input_size:
                return x
            if x.shape[1] == self.in_chans and x.shape[2:] == (self.input_size[1], self.input_size[0]):
                return x.transpose(2, 3)
            raise ValueError(
                "Unexpected audio tensor shape {} for input size {}".format(tuple(x.shape), self.input_size)
            )

        if x.ndim == 4 and self.in_chans != 1:
            if x.shape[1] != self.in_chans:
                raise ValueError("Expected {} channels, got {}.".format(self.in_chans, x.shape[1]))
            if x.shape[2:] != self.input_size:
                raise ValueError(
                    "Unexpected image tensor shape {} for input size {}".format(tuple(x.shape), self.input_size)
                )
        return x

    def forward_tokens(self, x):
        x = self._reshape_input(x)
        x = self.patch_embed(x)
        x = x + self.pos_embed.to(dtype=x.dtype, device=x.device)
        x = x + self.modality_token.to(dtype=x.dtype, device=x.device)

        for block in self.blocks_specific:
            x = block(x)
        for block in self.blocks_shared:
            x = block(x, self.modality)
        x = self.norm(x)
        return x

    def forward(self, x):
        tokens = self.forward_tokens(x)
        pooled = tokens.mean(dim=1)
        return self.proj(pooled)


class TemporalAttentiveStatisticsPooling(nn.Module):
    """Pool contextualized time tokens after averaging the frequency grid.

    PatchEmbed flattens frequency-major [frequency,time] in row-major order.
    A zero final scoring weight starts with uniform attention. Statistics use
    FP32 and a variance floor, including for constant or single-time inputs.
    """
    def __init__(self, embed_dim, grid_size, hidden_dim=128, eps=1e-5):
        super().__init__()
        if hidden_dim < 1 or not math.isfinite(eps) or eps <= 0:
            raise ValueError('Invalid ASP hidden dimension or variance floor')
        self.grid_size = tuple(grid_size)
        self.eps = float(eps)
        self.score = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.Tanh(),
                                   nn.Linear(hidden_dim, 1, bias=False))
        nn.init.xavier_uniform_(self.score[0].weight)
        nn.init.zeros_(self.score[0].bias)
        nn.init.zeros_(self.score[2].weight)

    def forward(self, tokens):
        frequency, time = self.grid_size
        if tokens.ndim != 3 or tokens.shape[1] != frequency * time:
            raise ValueError('ASP tokens do not match the frequency/time patch grid')
        frames = tokens.float().reshape(tokens.size(0), frequency, time, -1).mean(dim=1)
        weights = torch.softmax(self.score(frames), dim=1)
        mean = (weights * frames).sum(dim=1)
        variance = (weights * (frames - mean.unsqueeze(1)).square()).sum(dim=1)
        deviation = variance.clamp_min(self.eps).sqrt()
        return mean, deviation


class AudioEmb(SymmetricTransformerEncoder):
    def __init__(self, audio_size=(128, 512), out_dim=512, pooling='mean',
                 asp_hidden_dim=128, asp_eps=1e-5, **kwargs):
        if pooling not in ('mean', 'temporal_asp'):
            raise ValueError('Unknown audio pooling: ' + str(pooling))
        super().__init__(
            input_size=audio_size,
            in_chans=1,
            out_dim=out_dim,
            modality="a",
            **kwargs
        )
        self.pooling = pooling
        if pooling == 'temporal_asp':
            # Attach after the legacy initializer, which would overwrite zeros.
            self.asp = TemporalAttentiveStatisticsPooling(
                self.embed_dim, self.patch_embed.grid_size, asp_hidden_dim, asp_eps)
            self.std_proj = nn.Linear(self.embed_dim, out_dim, bias=False)
            nn.init.zeros_(self.std_proj.weight)

    def forward(self, x):
        if self.pooling == 'mean':
            return super().forward(x)
        mean, deviation = self.asp(self.forward_tokens(x))
        return self.proj(mean) + self.std_proj(deviation)


class SpatialAttentiveMeanPooling(nn.Module):
    """Scalar weights over contextualized spatial tokens; initially uniform."""
    def __init__(self, embed_dim, hidden_dim=128):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError('face_attn_hidden_dim must be positive')
        self.score = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.Tanh(),
                                   nn.Linear(hidden_dim, 1, bias=False))
        nn.init.xavier_uniform_(self.score[0].weight)
        nn.init.zeros_(self.score[0].bias)
        nn.init.zeros_(self.score[2].weight)

    def attention_weights(self, tokens):
        if tokens.ndim != 3 or tokens.size(1) < 1:
            raise ValueError('Spatial pooling expects nonempty [batch,tokens,channels]')
        return torch.softmax(self.score(tokens.float()), dim=1)

    def forward(self, tokens):
        return (self.attention_weights(tokens) * tokens.float()).sum(dim=1)


class FaceEmb(SymmetricTransformerEncoder):
    def __init__(self, face_size=(224, 224), out_dim=512, pooling='mean',
                 face_attn_hidden_dim=128, **kwargs):
        if pooling not in ('mean', 'spatial_attention'):
            raise ValueError('Unknown face pooling: ' + str(pooling))
        super().__init__(
            input_size=face_size,
            in_chans=3,
            out_dim=out_dim,
            modality="v",
            **kwargs
        )
        self.pooling = pooling
        if pooling == 'spatial_attention':
            self.attention = SpatialAttentiveMeanPooling(self.embed_dim, face_attn_hidden_dim)

    def forward_with_attention(self, x):
        tokens = self.forward_tokens(x)
        weights = self.attention.attention_weights(tokens)
        return self.proj((weights * tokens.float()).sum(dim=1)), weights

    def forward(self, x):
        if self.pooling == 'mean':
            return super().forward(x)
        return self.forward_with_attention(x)[0]


class FVTransformerWrapper(nn.Module):
    def __init__(
        self,
        out_dim=512,
        embed_dim=768,
        patch_size=16,
        depth=12,
        modality_specific_depth=11,
        num_heads=12,
        audio_size=(128, 512),
        face_size=(224, 224),
        mlp_ratio=4.0,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        audio_pooling='mean',
        face_pooling='mean',
        face_attn_hidden_dim=128,
        asp_hidden_dim=128,
        asp_eps=1e-5,
        **kwargs
    ):
        super().__init__()
        if face_pooling not in ('mean', 'spatial_attention'):
            raise ValueError('Unknown face pooling: ' + str(face_pooling))
        common_kwargs = dict(
            out_dim=out_dim,
            embed_dim=embed_dim,
            patch_size=patch_size,
            depth=depth,
            modality_specific_depth=modality_specific_depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
        )
        self.voice_subnet = AudioEmb(audio_size=audio_size, pooling=audio_pooling,
                                    asp_hidden_dim=asp_hidden_dim, asp_eps=asp_eps, **common_kwargs)
        self.face_subnet = FaceEmb(face_size=face_size, pooling=face_pooling,
                                  face_attn_hidden_dim=face_attn_hidden_dim, **common_kwargs)

    def forward(self, audio, frame):
        audio_emb = self.voice_subnet(audio)
        frame_emb = self.face_subnet(frame)
        return audio_emb, frame_emb
