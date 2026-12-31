# Copyright 2026 Birla AI Labs
# SPDX-License-Identifier: Apache-2.0
"""The Yug-1.5 architecture.

Yug-1.5 keeps Yug's univariate stack: the same patch embedding, frequency
embedding, causal RevIn, RoPE self-attention over target patches, SwiGLU MLPs
and output head, under the same module names. What changed is the covariate
path, which is smaller and per patch:

* the covariate channels run their own causal self-attention over time
  (``self_attn_var``) and their own MLP (``variate_ffn``);
* at every patch position, the target token attends over the covariate tokens
  of that same patch (``cross_attn_1``). Nothing crosses the time axis there, so
  the model stays causal: a covariate token at patch ``t`` has only seen
  patches ``<= t``;
* the last layer has no ``variate_ffn``: nothing reads the covariates after it.

Two numerical details differ from :mod:`yug.model` and are kept because this
is how the checkpoint was trained and evaluated: the RoPE angles are computed
in float32 whatever the activation dtype (``fp32_angles``), and attention masks
are boolean rather than additive. Both agree with Yug's code at float32 up to
rounding.

Module and attribute names in this file are part of the checkpoint format:
renaming any of them breaks ``load_state_dict`` against published weights.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model import (
    CausalReversibleInstanceNorm,
    Yug_FrequencyEmbedding,
    Yug_MLP,
    Yug_ResidualBlock,
)

__all__ = [
    "Yug1p5Model",
    "Yug1p5RoPEEmbedding",
    "Yug1p5SelfAttention",
    "Yug1p5CrossAttention",
    "Yug1p5DecoderLayer",
]


class Yug1p5RoPEEmbedding(nn.Module):
    """Rotary position embedding on the absolute patch index, float32 angles.

    Pairs adjacent dimensions (``repeat_interleave(2)``), like Yug's. The angles,
    cosines and sines are always computed in float32 and cast to the activation
    dtype only at the end, so the table does not depend on the dtype it is
    first used in. :class:`~yug.engine.CachedUnivariateEngine` reads
    ``fp32_angles`` to build the same table.
    """

    fp32_angles = True
    inv_freq: torch.Tensor

    def __init__(self, dim: int, max_seq_len: int = 8192, base: int = 10000) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        inv_freq = 1.0 / (self.base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

        self._seq_len_cached = 0
        self._cos_cached: torch.Tensor | None = None
        self._sin_cached: torch.Tensor | None = None
        self._cast_cache: dict[torch.dtype, tuple[torch.Tensor, torch.Tensor]] = {}

    def _update_cache(self, seq_len: int, device, dtype):
        """cos/sin for positions ``0 .. seq_len-1``, in ``dtype``."""
        device = torch.device(device)
        if (
            self._cos_cached is None
            or seq_len > self._seq_len_cached
            or self._cos_cached.device != device
        ):
            self._seq_len_cached = max(seq_len, self._seq_len_cached)
            t = torch.arange(self._seq_len_cached, device=device, dtype=torch.float32)
            inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
            emb = (t[:, None] * inv_freq[None, :]).repeat_interleave(2, dim=-1)
            self._cos_cached = emb.cos()
            self._sin_cached = emb.sin()
            self._cast_cache = {}

        cached = self._cast_cache.get(dtype)
        if cached is None:
            assert self._cos_cached is not None and self._sin_cached is not None
            cached = (self._cos_cached.to(dtype), self._sin_cached.to(dtype))
            self._cast_cache[dtype] = cached
        return cached[0][:seq_len], cached[1][:seq_len]

    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """``[x0, x1] -> [-x1, x0]`` within each adjacent pair."""
        x = x.reshape(*x.shape[:-1], -1, 2)
        x_rotated = torch.stack([-x[..., 1], x[..., 0]], dim=-1)
        return x_rotated.reshape(*x.shape[:-2], -1)

    def apply_rotary_pos_emb(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[-2]
        cos, sin = self._update_cache(seq_len, x.device, x.dtype)
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
        return (x * cos) + (self.rotate_half(x) * sin)


class Yug1p5SelfAttention(nn.Module):
    """Pre-norm causal self-attention over patches, with RoPE.

    Accepts ``(B, S, D)`` or ``(B, V, S, D)``; the variate axis is folded into
    the batch for the SDPA call. ``attn_mask`` marks the patches that hold data,
    ``(B, S)`` or ``(B, V, S)``: an empty patch is never a key, and its own
    output is zero.
    """

    def __init__(
        self,
        num_attn_heads: int = 8,
        d_model: int = 1280,
        dropout: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        assert d_model % num_attn_heads == 0
        self.num_attn_heads = num_attn_heads
        self.d_model = d_model
        self.head_dim = d_model // num_attn_heads

        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

        self.rope = Yug1p5RoPEEmbedding(dim=self.head_dim)
        # Applied to the attention output rather than inside SDPA: the fused
        # kernels reject a non-zero dropout_p.
        self.attn_dropout = nn.Dropout(dropout)
        self.layer_norm1 = nn.RMSNorm(d_model, eps=eps)

        self._causal_cache: torch.Tensor | None = None

    def _causal_mask(self, seq_len: int, device) -> torch.Tensor:
        c = self._causal_cache
        if c is None or c.size(0) < seq_len or c.device != device:
            c = torch.ones(seq_len, seq_len, device=device, dtype=torch.bool).tril_()
            self._causal_cache = c
        return c[:seq_len, :seq_len]

    def forward(self, x: torch.Tensor, attn_mask=None) -> torch.Tensor:
        univariate = False
        if x.dim() < 4:
            univariate = True
            batch_size, seq_len, d_model = x.size()
            x = x.view(batch_size, 1, seq_len, d_model)

        batch_size, num_variates, seq_len, d_model = x.size()
        x = self.layer_norm1(x)

        shape = (batch_size, num_variates, seq_len, self.num_attn_heads, self.head_dim)
        Q = self.query(x).view(shape).transpose(2, 3)
        K = self.key(x).view(shape).transpose(2, 3)
        V = self.value(x).view(shape).transpose(2, 3)

        orig = Q.shape
        Q = self.rope.apply_rotary_pos_emb(Q.reshape(-1, seq_len, self.head_dim))
        K = self.rope.apply_rotary_pos_emb(K.reshape(-1, seq_len, self.head_dim))
        Q = Q.reshape(orig)
        K = K.reshape(orig)

        b_v = batch_size * num_variates
        q_4d = Q.reshape(b_v, self.num_attn_heads, seq_len, self.head_dim)
        k_4d = K.reshape(b_v, self.num_attn_heads, seq_len, self.head_dim)
        v_4d = V.reshape(b_v, self.num_attn_heads, seq_len, self.head_dim)

        if attn_mask is None:
            attn_output = F.scaled_dot_product_attention(
                q_4d, k_4d, v_4d, is_causal=True, dropout_p=0.0
            )
        else:
            causal = self._causal_mask(seq_len, x.device)
            if attn_mask.dim() == 3:  # (B, V, S)
                key_ok = attn_mask.bool().unsqueeze(2).unsqueeze(3)
            else:  # (B, S)
                key_ok = attn_mask.bool().unsqueeze(1).unsqueeze(2).unsqueeze(3)
            keep = causal.view(1, 1, 1, seq_len, seq_len) & key_ok
            keep = keep.expand(batch_size, num_variates, 1, seq_len, seq_len).reshape(
                b_v, 1, seq_len, seq_len
            )
            attn_output = F.scaled_dot_product_attention(
                q_4d, k_4d, v_4d, attn_mask=keep, dropout_p=0.0
            )

        attn_output = (
            attn_output.reshape(
                batch_size, num_variates, self.num_attn_heads, seq_len, self.head_dim
            )
            .transpose(2, 3)
            .contiguous()
            .view(batch_size, num_variates, seq_len, d_model)
        )
        attn_output = self.out(attn_output)
        attn_output = self.attn_dropout(attn_output)

        # nan_to_num before the output mask: a padding query whose entire causal
        # window is also padding gives softmax over no key, which is NaN. That
        # position is zeroed by the mask anyway, so NaN -> 0 is correct.
        if attn_mask is not None:
            if attn_mask.dim() == 3:
                output_mask = attn_mask.unsqueeze(-1)
            else:
                output_mask = attn_mask.unsqueeze(1).unsqueeze(-1)
            attn_output = attn_output.nan_to_num(0.0) * output_mask

        if univariate:
            return attn_output.view(batch_size, seq_len, d_model)
        return attn_output


class Yug1p5CrossAttention(nn.Module):
    """Per-patch attention from the target to its covariates.

    At every patch position ``s`` the one target token (the query) attends over
    the ``V`` covariate tokens of that same patch: each (batch, patch, head)
    attention is ``1 x V``, and the time axis never enters it. There is no
    causal mask because nothing crosses time here.

    A score is masked wherever the target token or the covariate token is an
    empty patch. A row with no valid key returns zero.

    ``q_mem`` ``(B, S, D)`` with ``attn_mask_q`` ``(B, S)``; ``kv_mem``
    ``(B, V, S, D)`` with ``attn_mask_kv`` ``(B, V, S)``. Returns ``(B, S, D)``.
    """

    def __init__(
        self,
        num_attn_heads: int = 8,
        d_model: int = 1280,
        dropout: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        assert d_model % num_attn_heads == 0
        self.num_attn_heads = num_attn_heads
        self.d_model = d_model
        self.head_dim = d_model // num_attn_heads

        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

        self.layer_norm1 = nn.RMSNorm(d_model, eps=1e-6)
        self.layer_norm2 = nn.RMSNorm(d_model, eps=1e-6)
        self.attn_dropout = nn.Dropout(dropout)

        self.q_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=eps)

    def forward(self, q_mem, kv_mem, attn_mask_q=None, attn_mask_kv=None):
        batch_size, seq_len, d_model = q_mem.size()
        _, num_variates, seq_len_kv, _ = kv_mem.size()
        if seq_len_kv != seq_len:
            raise ValueError(
                f"per-patch cross attention needs as many covariate patches as target "
                f"patches, got {seq_len_kv} and {seq_len}"
            )
        H, hd = self.num_attn_heads, self.head_dim
        b_s = batch_size * seq_len

        q_mem = self.layer_norm1(q_mem)
        kv_mem = self.layer_norm2(kv_mem)

        Q = self.q_norm(self.query(q_mem).view(batch_size, seq_len, H, hd))
        K = self.k_norm(self.key(kv_mem).view(batch_size, num_variates, seq_len, H, hd))
        V = self.value(kv_mem).view(batch_size, num_variates, seq_len, H, hd)

        # One attention problem per (batch, patch): 1 query x V keys. K and V are
        # permuted before the reshape, because V sits in front of H in memory.
        q_4d = Q.reshape(b_s, H, 1, hd)
        k_4d = K.permute(0, 2, 3, 1, 4).reshape(b_s, H, num_variates, hd)
        v_4d = V.permute(0, 2, 3, 1, 4).reshape(b_s, H, num_variates, hd)

        keep = None
        if attn_mask_kv is not None:
            keep = attn_mask_kv.bool().transpose(1, 2)  # (B, S, V)
        if attn_mask_q is not None:
            q_ok = attn_mask_q.bool().unsqueeze(-1)  # (B, S, 1)
            keep = (
                q_ok.expand(batch_size, seq_len, num_variates)
                if keep is None
                else keep & q_ok
            )

        bool_mask, has_key = None, None
        if keep is not None:
            # A row with no valid key would be a softmax over nothing (NaN); let it
            # attend to everything, which is finite, and zero it below.
            has_key = keep.any(dim=-1)  # (B, S)
            keep = keep | ~has_key.unsqueeze(-1)
            bool_mask = keep.reshape(b_s, 1, 1, num_variates)

        attn_output = F.scaled_dot_product_attention(
            q_4d, k_4d, v_4d, attn_mask=bool_mask, dropout_p=0.0
        )
        attn_output = attn_output.reshape(batch_size, seq_len, d_model)
        if has_key is not None:
            attn_output = attn_output * has_key.unsqueeze(-1).to(attn_output.dtype)
        attn_output = self.out(attn_output)
        return self.attn_dropout(attn_output)


class Yug1p5DecoderLayer(nn.Module):
    """One decoder block.

    Target: causal self-attention over time, then (with covariates) per-patch
    attention over the covariates, then the MLP. Covariates: causal
    self-attention over time, which feeds the cross-attention, then their own
    MLP (``has_variate_ffn``; the last layer has none, since nothing reads the
    covariates after it). Without covariates only the target path runs.
    """

    def __init__(
        self,
        num_attn_heads: int = 8,
        d_model: int = 1280,
        dropout: float = 0.1,
        eps: float = 1e-6,
        num_decoder_layers: int = 8,
        expansion: float = 1,
        has_variate_ffn: bool = True,
    ) -> None:
        super().__init__()

        self.self_attn_tar = Yug1p5SelfAttention(
            num_attn_heads=num_attn_heads, d_model=d_model, dropout=dropout
        )
        self.self_attn_var = Yug1p5SelfAttention(
            num_attn_heads=num_attn_heads, d_model=d_model, dropout=dropout
        )
        self.cross_attn_1 = Yug1p5CrossAttention(
            num_attn_heads=num_attn_heads, d_model=d_model, dropout=dropout
        )
        self.mlp = Yug_MLP(
            hidden_size=d_model,
            eps=eps,
            num_decoder_layers=num_decoder_layers,
            expansion=expansion,
        )
        self.output_tar_norm = nn.RMSNorm(d_model, eps=eps, elementwise_affine=False)

        self.has_variate_ffn = has_variate_ffn
        if has_variate_ffn:
            self.variate_ffn_norm = nn.RMSNorm(d_model, eps=eps)
            self.variate_ffn = Yug_MLP(
                hidden_size=d_model,
                num_decoder_layers=num_decoder_layers,
                expansion=expansion,
            )
            self.variate_ffn_drop = nn.Dropout(dropout)

    def forward(
        self, target, variates=None, attn_mask_target=None, attn_mask_variates=None
    ):
        residual = target
        target = self.self_attn_tar(target, attn_mask=attn_mask_target)
        target = residual + target

        if variates is not None:
            variates = variates + self.self_attn_var(
                variates, attn_mask=attn_mask_variates
            )
            target = target + self.cross_attn_1(
                target,
                variates,
                attn_mask_q=attn_mask_target,
                attn_mask_kv=attn_mask_variates,
            )
            if self.has_variate_ffn:
                var_residual = variates
                variates = self.variate_ffn_norm(variates)
                variates = var_residual + self.variate_ffn_drop(
                    self.variate_ffn(variates)
                )

        residual_for_mlp = target
        target = self.output_tar_norm(target)
        target = residual_for_mlp + self.mlp(target)

        return target, variates


class Yug1p5Model(nn.Module):
    """The full Yug-1.5 forecaster.

    Same interface as :class:`~yug.model.Yug_Model`: ``forward`` takes patched
    input and returns ``(predictions, mean, std)``, where ``predictions`` is
    ``(B, T, output_patches * n_quantiles * patch_len)``, a forecast block
    anchored at every input patch.

    ``variates`` are past covariates, ``(B, V, T, patch_len)``, observed over
    the same patches as the target.

    ``num_input_patches`` keeps the patches from that index on out of the
    normalisation statistics, as in Yug; the pipeline only ever passes the full
    length, which changes nothing.
    """

    def __init__(self, config: Mapping[str, Any] | Any) -> None:
        super().__init__()

        if hasattr(config, "to_arch_dict"):
            config = config.to_arch_dict()
        config = dict(config)
        self.config = config
        n_layers = config["num_decoder_layers"]

        self.input_layer = Yug_ResidualBlock(
            in_features=config["patch_len"] * 2,
            hidden_features=config["hidden_dim"],
            out_features=config["d_model"],
            bias=True,
        )
        self.freq_embedding = Yug_FrequencyEmbedding(
            freq_num=config["freq_num"], out_features=config["d_model"]
        )
        self.decoder_layers = nn.ModuleList(
            [
                Yug1p5DecoderLayer(
                    num_attn_heads=config["num_attn_heads"],
                    d_model=config["d_model"],
                    dropout=config["dropout"],
                    eps=config["eps"],
                    num_decoder_layers=n_layers,
                    expansion=config.get("expansion", 1),
                    has_variate_ffn=i < n_layers - 1,
                )
                for i in range(n_layers)
            ]
        )
        self.output_layer = Yug_ResidualBlock(
            in_features=config["d_model"],
            hidden_features=config["hidden_dim"],
            out_features=config["output_dim"] * len(config["quantiles"]),
            bias=True,
            is_output_layer=True,
        )

        self.input_norm_tar = nn.RMSNorm(config["d_model"], eps=config.get("eps", 1e-5))
        self.input_norm_var = nn.RMSNorm(config["d_model"], eps=config.get("eps", 1e-5))
        self.output_norm = nn.RMSNorm(config["d_model"], eps=config.get("eps", 1e-5))

        self._output_patches = config["output_dim"] // config["patch_len"]
        self._num_quantiles = len(config["quantiles"])
        self._patch_len = config["patch_len"]

        self.CausalRevIn = CausalReversibleInstanceNorm(eps=config["eps"])

    @staticmethod
    def _stats_mask(mask: torch.Tensor, num_input_patches) -> torch.Tensor:
        """``mask`` with the patches from ``num_input_patches`` on left out."""
        if num_input_patches is None:
            return mask
        patch_axis = mask.dim() - 2
        positions = torch.arange(mask.shape[patch_axis], device=mask.device)
        positions = positions.reshape(-1, 1)
        if isinstance(num_input_patches, torch.Tensor):
            cutoffs = num_input_patches.to(mask.device).reshape(
                -1, *([1] * (mask.dim() - 1))
            )
            return mask * (positions < cutoffs)
        return mask * (positions < num_input_patches)

    def forward(
        self,
        target: torch.Tensor,
        variates: torch.Tensor | None = None,
        attn_mask_target: torch.Tensor | None = None,
        attn_mask_variates: torch.Tensor | None = None,
        freq_id=8,
        scale=1,
        num_input_patches: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        weight_dtype = self.input_layer.input_layer.weight.dtype

        if attn_mask_target is None:
            attn_mask_target = torch.ones_like(target)

        target, target_mean, target_std = self.CausalRevIn(
            target, self._stats_mask(attn_mask_target, num_input_patches)
        )
        target = target.to(weight_dtype)
        target = torch.cat([target, attn_mask_target.to(weight_dtype)], dim=-1)
        target = self.input_layer(target)

        freq_emb = self.freq_embedding(freq_id, scale=scale)
        if freq_emb.dim() == 1:
            freq_emb = freq_emb.unsqueeze(0)
        freq_emb = freq_emb.unsqueeze(1)  # (B, 1, d_model)

        target = target + freq_emb
        target = self.input_norm_tar(target)

        patch_mask_target = (attn_mask_target.sum(dim=-1) > 0).to(weight_dtype)

        patch_mask_variates = None
        if variates is not None:
            if attn_mask_variates is None:
                attn_mask_variates = torch.ones_like(variates)

            variates, _, _ = self.CausalRevIn(
                variates, self._stats_mask(attn_mask_variates, num_input_patches)
            )
            variates = variates.to(weight_dtype)
            variates = torch.cat([variates, attn_mask_variates.to(weight_dtype)], dim=-1)
            variates = self.input_layer(variates)
            variates = variates + freq_emb.unsqueeze(1)  # (B, 1, 1, d_model)
            variates = self.input_norm_var(variates)

            patch_mask_variates = (attn_mask_variates.sum(dim=-1) > 0).to(weight_dtype)

        for layer in self.decoder_layers:
            target, variates = layer(
                target,
                variates,
                attn_mask_target=patch_mask_target,
                attn_mask_variates=patch_mask_variates,
            )

        target = self.output_norm(target)
        target = self.output_layer(target)
        target = self.CausalRevIn.denormalize(target, target_mean, target_std)
        return target, target_mean, target_std
