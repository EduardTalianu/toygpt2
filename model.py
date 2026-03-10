from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MindConfig:
    vocab_size: int = 32000
    d_model: int = 744
    n_layers: int = 12
    n_heads: int = 12
    d_ff: int = 2976
    max_seq_len: int = 256
    cache_max_len: int = 256
    tie_embeddings: bool = True
    attn_dropout: float = 0.0
    resid_dropout: float = 0.0
    rope_base: float = 10000.0
    attn_local_window: int = 64
    pointer_enabled: bool = True
    pointer_dim: int = 128
    pointer_gate_init: float = -1.5

    # Fine-grained DeepSeek-style MoE settings.
    moe_n_shared_experts: int = 1
    moe_n_routed_experts: int = 16
    moe_top_k: int = 4
    moe_expert_d_ff: int = 64
    moe_delta_scale: float = 0.07
    moe_router_jitter: float = 0.0
    moe_top_layers: int = 3
    moe_capacity_factor: float = 1.25

    # Best-model active Q-star settings.
    qstar_gamma: float = 0.90
    qstar_target_mode: str = "td0"  # td0 | mc
    qstar_reward_scale: float = 0.25
    qstar_huber_beta: float = 0.5

    # Global-best planner settings.
    planner_enabled: bool = True
    planner_surprise_scale: float = 14.0
    planner_entropy_center: float = 0.35
    planner_gate_init: float = 0.2
    planner_gate_floor: float = 0.35
    planner_mix_init: float = 2.00

    # TTT-style dynamic adapter inside Mamba blocks.
    ttt_enabled: bool = True
    ttt_rank: int = 64
    ttt_lr: float = 0.05
    ttt_scale: float = 0.10
    ttt_grad_clip: float = 1.0


def _causal_mask(t: int, device: torch.device) -> torch.Tensor:
    m = torch.ones((t, t), device=device, dtype=torch.bool).tril()
    return m.view(1, 1, t, t)


def _split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    b, t, d = x.shape
    dh = d // n_heads
    return x.view(b, t, n_heads, dh).transpose(1, 2)


def _merge_heads(x: torch.Tensor) -> torch.Tensor:
    b, h, t, dh = x.shape
    return x.transpose(1, 2).contiguous().view(b, t, h * dh)


def _apply_rope(x: torch.Tensor, *, start_pos: int, base: float) -> torch.Tensor:
    # x: (B, H, T, Dh)
    b, h, t, dh = x.shape
    if (dh % 2) != 0:
        return x
    half = dh // 2
    pos = torch.arange(start_pos, start_pos + t, device=x.device, dtype=torch.float32)
    freq_idx = torch.arange(0, half, device=x.device, dtype=torch.float32)
    inv_freq = torch.pow(torch.tensor(float(base), device=x.device), -freq_idx / float(half))
    theta = torch.outer(pos, inv_freq)  # (T, Dh/2)
    cos = torch.cos(theta).unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    sin = torch.sin(theta).unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _swiglu_hidden(d_ff: int) -> int:
    # Parameter-matched SwiGLU width: 3 * d * h ~= 2 * d * d_ff => h ~= 2/3 d_ff.
    h = max(8, int((2.0 * float(d_ff)) / 3.0))
    return (h // 8) * 8


class MoEExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        h = _swiglu_hidden(d_ff)
        self.fc1 = nn.Linear(d_model, h)
        self.fc_gate = nn.Linear(d_model, h)
        self.fc2 = nn.Linear(h, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)) * self.fc_gate(x))


class FineGrainedMoE(nn.Module):
    def __init__(
        self,
        cfg: MindConfig,
        shared_experts: nn.ModuleList,
        routed_experts: nn.ModuleList,
    ):
        super().__init__()
        self.cfg = cfg
        self.shared_experts = shared_experts
        self.routed_experts = routed_experts
        self.router = nn.Linear(cfg.d_model, cfg.moe_n_routed_experts, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        n = flat.shape[0]

        shared_out = torch.zeros_like(flat)
        for expert in self.shared_experts:
            shared_out = shared_out + expert(flat).to(shared_out.dtype)

        router_logits = self.router(flat)
        if self.training and self.cfg.moe_router_jitter > 0.0:
            router_logits = router_logits + self.cfg.moe_router_jitter * torch.randn_like(router_logits)
        router_probs = F.softmax(router_logits, dim=-1)
        router_entropy = -(router_probs * (router_probs + 1e-8).log()).sum(dim=-1).mean()
        k = int(max(1, min(int(self.cfg.moe_top_k), int(self.cfg.moe_n_routed_experts))))
        topk_probs, topk_idx = torch.topk(router_probs, k=k, dim=-1)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        router_z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()

        routed_out = torch.zeros_like(flat)
        assignments = topk_idx.reshape(-1)
        counts = torch.bincount(assignments, minlength=self.cfg.moe_n_routed_experts).to(flat.dtype).to(flat.device)
        for ei, expert in enumerate(self.routed_experts):
            m = topk_idx == ei
            if bool(m.any().item()):
                token_idx, rank_idx = torch.nonzero(m, as_tuple=True)
                expert_in = flat[token_idx]
                expert_out = expert(expert_in).to(routed_out.dtype)
                expert_w = topk_probs[token_idx, rank_idx].unsqueeze(-1).to(routed_out.dtype)
                routed_out[token_idx] = routed_out[token_idx] + expert_out * expert_w

        frac = counts / float(max(1, n * k))
        mean_prob = router_probs.mean(dim=0)
        aux = float(self.cfg.moe_n_routed_experts) * torch.sum(frac * mean_prob)
        load_mean = frac.mean()
        load_cv = frac.std(unbiased=False) / load_mean.clamp_min(1e-6)
        active = (counts > 0).to(flat.dtype).mean()
        dropped_frac = torch.tensor(0.0, device=flat.device, dtype=flat.dtype)
        out = shared_out + routed_out
        return out.reshape(b, t, d), aux, active, router_z_loss, dropped_frac, router_entropy, load_cv


class Block(nn.Module):
    def __init__(
        self,
        cfg: MindConfig,
        layer_idx: int,
        shared_experts: nn.ModuleList,
        routed_experts: nn.ModuleList,
    ):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        d = cfg.d_model
        self.ln1 = nn.LayerNorm(d)
        self.qk1qk2v = nn.Linear(d, 5 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.diff_lambda = nn.Parameter(torch.tensor(0.5))
        self.local_fuse_gate = nn.Linear(d, 1, bias=True)
        self.ln2 = nn.LayerNorm(d)
        h = _swiglu_hidden(cfg.d_ff)
        self.fc1 = nn.Linear(d, h)
        self.fc_gate = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)
        self.moe = FineGrainedMoE(cfg, shared_experts=shared_experts, routed_experts=routed_experts)
        self.resid_drop = nn.Dropout(cfg.resid_dropout)

    def _moe_enabled_for_layer(self) -> bool:
        top = int(self.cfg.moe_top_layers)
        if top <= 0 or top >= int(self.cfg.n_layers):
            return True
        first = int(self.cfg.n_layers) - top
        return self.layer_idx >= first

    def self_attention(
        self,
        h: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        past_k: Optional[torch.Tensor],
        past_v: Optional[torch.Tensor],
        use_cache: bool,
        start_pos: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        b, t, d = h.shape
        hcount = self.cfg.n_heads
        dh = d // hcount
        local_w = int(max(1, self.cfg.attn_local_window))
        qk1qk2v = self.qk1qk2v(h)
        q1, k1, q2, k2, v = qk1qk2v.chunk(5, dim=-1)
        q1 = _split_heads(q1, hcount)
        k1 = _split_heads(k1, hcount)
        q2 = _split_heads(q2, hcount)
        k2 = _split_heads(k2, hcount)
        v = _split_heads(v, hcount)
        q1 = _apply_rope(q1, start_pos=start_pos, base=float(self.cfg.rope_base))
        k1 = _apply_rope(k1, start_pos=start_pos, base=float(self.cfg.rope_base))
        q2 = _apply_rope(q2, start_pos=start_pos, base=float(self.cfg.rope_base))
        k2 = _apply_rope(k2, start_pos=start_pos, base=float(self.cfg.rope_base))
        lam = torch.sigmoid(self.diff_lambda).to(dtype=h.dtype)
        if past_k is not None and past_v is not None:
            pk1, pk2 = torch.split(past_k, dh, dim=-1)
            k1_cat = torch.cat([pk1, k1], dim=2)
            k2_cat = torch.cat([pk2, k2], dim=2)
            v_cat = torch.cat([past_v, v], dim=2)

            # Global path.
            s1 = torch.matmul(q1, k1_cat.transpose(-2, -1)) / (dh**0.5)
            s2 = torch.matmul(q2, k2_cat.transpose(-2, -1)) / (dh**0.5)
            attn_g = F.softmax(s1, dim=-1) - lam * F.softmax(s2, dim=-1)
            out_g = torch.matmul(attn_g, v_cat)

            # Local path (last W keys only).
            k1_loc = k1_cat[:, :, -local_w:, :]
            k2_loc = k2_cat[:, :, -local_w:, :]
            v_loc = v_cat[:, :, -local_w:, :]
            s1_loc = torch.matmul(q1, k1_loc.transpose(-2, -1)) / (dh**0.5)
            s2_loc = torch.matmul(q2, k2_loc.transpose(-2, -1)) / (dh**0.5)
            attn_l = F.softmax(s1_loc, dim=-1) - lam * F.softmax(s2_loc, dim=-1)
            out_l = torch.matmul(attn_l, v_loc)

            g = torch.sigmoid(self.local_fuse_gate(h)).to(dtype=out_g.dtype).unsqueeze(1)
            out = (1.0 - g) * out_g + g * out_l
            nk = torch.cat([k1_cat, k2_cat], dim=-1) if use_cache else None
            nv = v_cat if use_cache else None
        else:
            # Global path.
            s1 = torch.matmul(q1, k1.transpose(-2, -1)) / (dh**0.5)
            s2 = torch.matmul(q2, k2.transpose(-2, -1)) / (dh**0.5)
            if attn_mask is not None:
                s1 = s1.masked_fill(~attn_mask, float("-inf"))
                s2 = s2.masked_fill(~attn_mask, float("-inf"))
            attn_g = F.softmax(s1, dim=-1) - lam * F.softmax(s2, dim=-1)
            out_g = torch.matmul(attn_g, v)

            # Local window causal mask path.
            idx = torch.arange(t, device=h.device)
            local_mask_2d = (idx.unsqueeze(0) <= idx.unsqueeze(1)) & (
                idx.unsqueeze(0) >= (idx.unsqueeze(1) - (local_w - 1))
            )
            local_mask = local_mask_2d.view(1, 1, t, t)
            s1_loc = s1.masked_fill(~local_mask, float("-inf"))
            s2_loc = s2.masked_fill(~local_mask, float("-inf"))
            attn_l = F.softmax(s1_loc, dim=-1) - lam * F.softmax(s2_loc, dim=-1)
            out_l = torch.matmul(attn_l, v)

            g = torch.sigmoid(self.local_fuse_gate(h)).to(dtype=out_g.dtype).unsqueeze(1)
            out = (1.0 - g) * out_g + g * out_l
            nk = torch.cat([k1, k2], dim=-1) if use_cache else None
            nv = v if use_cache else None
        out = _merge_heads(out)
        return self.proj(out), nk, nv

    def forward(
        self,
        h: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        past_k: Optional[torch.Tensor],
        past_v: Optional[torch.Tensor],
        use_cache: bool,
        start_pos: int,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        x = self.ln1(h)
        sa, nk, nv = self.self_attention(x, attn_mask, past_k, past_v, use_cache, start_pos)
        h = h + self.resid_drop(sa)
        x = self.ln2(h)
        ff_dense = self.fc2(F.silu(self.fc1(x)) * self.fc_gate(x))
        moe_aux = torch.tensor(0.0, device=h.device)
        moe_active = torch.tensor(0.0, device=h.device)
        router_z_loss = torch.tensor(0.0, device=h.device)
        moe_dropped_frac = torch.tensor(0.0, device=h.device)
        router_entropy = torch.tensor(0.0, device=h.device)
        router_load_cv = torch.tensor(0.0, device=h.device)
        ff = ff_dense
        if self._moe_enabled_for_layer():
            ff_moe, moe_aux, moe_active, router_z_loss, moe_dropped_frac, router_entropy, router_load_cv = self.moe(x)
            ff = ff_dense + float(self.cfg.moe_delta_scale) * ff_moe
        h = h + self.resid_drop(ff)
        return h, nk, nv, moe_aux, moe_active, router_z_loss, moe_dropped_frac, router_entropy, router_load_cv


class MambaBlock(nn.Module):
    def __init__(
        self,
        cfg: MindConfig,
        layer_idx: int,
        shared_experts: nn.ModuleList,
        routed_experts: nn.ModuleList,
    ):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        d = cfg.d_model
        self.ln1 = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 3 * d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.ssm_a_log = nn.Parameter(torch.zeros(d))
        self.ssm_b = nn.Parameter(torch.ones(d))
        self.ssm_c = nn.Parameter(torch.ones(d))
        self.ssm_d = nn.Parameter(torch.zeros(d))
        self.ssm_dt_bias = nn.Parameter(torch.zeros(d))
        self.ssm_pos_decay = nn.Parameter(torch.tensor(0.002))
        r = max(8, int(cfg.ttt_rank))
        self.ttt_rank = r
        self.ttt_in = nn.Linear(d, r, bias=False)
        self.ttt_out = nn.Linear(r, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        h = _swiglu_hidden(cfg.d_ff)
        self.fc1 = nn.Linear(d, h)
        self.fc_gate = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)
        self.moe = FineGrainedMoE(cfg, shared_experts=shared_experts, routed_experts=routed_experts)
        self.resid_drop = nn.Dropout(cfg.resid_dropout)
        self.last_ttt_steps: float = 0.0
        self.last_ttt_lr: float = 0.0

    def _moe_enabled_for_layer(self) -> bool:
        top = int(self.cfg.moe_top_layers)
        if top <= 0 or top >= int(self.cfg.n_layers):
            return True
        first = int(self.cfg.n_layers) - top
        return self.layer_idx >= first

    def forward(
        self,
        h: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        past_k: Optional[torch.Tensor],
        past_v: Optional[torch.Tensor],
        use_cache: bool,
        start_pos: int,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        del attn_mask, past_v
        b, t, d = h.shape
        x = self.ln1(h)
        u, g, dt = self.in_proj(x).chunk(3, dim=-1)
        u = torch.tanh(u)
        g = torch.sigmoid(g)
        dt = F.softplus(dt + self.ssm_dt_bias)
        base_a = -F.softplus(self.ssm_a_log).view(1, 1, d)
        b_coef = self.ssm_b.view(1, 1, d)
        c_coef = self.ssm_c.view(1, 1, d)
        d_coef = self.ssm_d.view(1, 1, d)

        if past_k is not None and past_k.dim() == 4 and past_k.size(2) > 0:
            packed = past_k[:, 0, -1, :].to(dtype=h.dtype)
            if packed.size(-1) >= d + (2 * self.ttt_rank):
                state = packed[:, :d]
                fast_w = packed[:, d : d + self.ttt_rank]
                fast_b = packed[:, d + self.ttt_rank : d + (2 * self.ttt_rank)]
            else:
                state = packed[:, :d]
                fast_w = torch.zeros((b, self.ttt_rank), device=h.device, dtype=h.dtype)
                fast_b = torch.zeros((b, self.ttt_rank), device=h.device, dtype=h.dtype)
        else:
            state = torch.zeros((b, d), device=h.device, dtype=h.dtype)
            fast_w = torch.zeros((b, self.ttt_rank), device=h.device, dtype=h.dtype)
            fast_b = torch.zeros((b, self.ttt_rank), device=h.device, dtype=h.dtype)

        pos = torch.arange(start_pos, start_pos + t, device=h.device, dtype=h.dtype)
        pos_decay = torch.exp(-F.softplus(self.ssm_pos_decay).to(dtype=h.dtype) * pos).view(1, t, 1)
        alpha = torch.exp(base_a * dt) * pos_decay
        alpha = alpha.clamp(min=1e-6, max=0.9999)
        inp_all = b_coef * u
        drive = (1.0 - alpha) * inp_all
        prefix = torch.cumprod(alpha, dim=1)
        # Closed-form SSD recurrence: s_t = P_t * (s0 + sum_{j<=t} drive_j / P_j).
        state_seq = prefix * (state.unsqueeze(1) + torch.cumsum(drive / prefix.clamp_min(1e-6), dim=1))
        y_seq = (c_coef * state_seq) + (d_coef * u)
        ttt_steps = 0.0
        ttt_lr = 0.0
        if bool(self.cfg.ttt_enabled):
            z_all = self.ttt_in(inp_all)
            chunk_size = max(1, t // 2)
            corr_chunks: List[torch.Tensor] = []
            clip = float(max(1e-6, self.cfg.ttt_grad_clip))
            lr = float(max(0.0, self.cfg.ttt_lr))
            for cs in range(0, t, chunk_size):
                ce = min(t, cs + chunk_size)
                z_chunk = z_all[:, cs:ce, :]
                pred_chunk = (z_chunk * fast_w.unsqueeze(1)) + fast_b.unsqueeze(1)
                corr_chunks.append(self.ttt_out(torch.tanh(pred_chunk)))
                if (ce - cs) > 1:
                    target_chunk = z_chunk[:, 1:, :].detach()
                    err = pred_chunk[:, :-1, :] - target_chunk
                    grad_w = torch.clamp((err * z_chunk[:, :-1, :]).mean(dim=1), min=-clip, max=clip)
                    grad_b = torch.clamp(err.mean(dim=1), min=-clip, max=clip)
                    # Titans-style surprise gate: larger prediction error => stronger write.
                    surprise = err.detach().norm(dim=-1).mean(dim=1, keepdim=True).clamp(0.0, 3.0)
                    adaptive_lr = lr * (1.0 + surprise)
                    fast_w = fast_w - adaptive_lr * grad_w
                    fast_b = fast_b - adaptive_lr * grad_b
                    ttt_steps += 1.0
                    ttt_lr = float(adaptive_lr.mean().detach().item())
            y_seq = y_seq + float(self.cfg.ttt_scale) * torch.cat(corr_chunks, dim=1)
        ssm_out = self.out_proj(g * y_seq)
        h = h + self.resid_drop(ssm_out)

        x = self.ln2(h)
        ff_dense = self.fc2(F.silu(self.fc1(x)) * self.fc_gate(x))
        moe_aux = torch.tensor(0.0, device=h.device)
        moe_active = torch.tensor(0.0, device=h.device)
        router_z_loss = torch.tensor(0.0, device=h.device)
        moe_dropped_frac = torch.tensor(0.0, device=h.device)
        router_entropy = torch.tensor(0.0, device=h.device)
        router_load_cv = torch.tensor(0.0, device=h.device)
        ff = ff_dense
        if self._moe_enabled_for_layer():
            ff_moe, moe_aux, moe_active, router_z_loss, moe_dropped_frac, router_entropy, router_load_cv = self.moe(x)
            ff = ff_dense + float(self.cfg.moe_delta_scale) * ff_moe
        h = h + self.resid_drop(ff)

        self.last_ttt_steps = ttt_steps
        self.last_ttt_lr = ttt_lr
        state = state_seq[:, -1, :]
        packed_state = torch.cat([state, fast_w, fast_b], dim=-1)
        nk = packed_state.unsqueeze(1).unsqueeze(1) if use_cache else None
        nv = nk
        return h, nk, nv, moe_aux, moe_active, router_z_loss, moe_dropped_frac, router_entropy, router_load_cv


class MindTransformer(nn.Module):
    def __init__(self, cfg: MindConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        shared_experts = nn.ModuleList(
            [MoEExpert(cfg.d_model, cfg.moe_expert_d_ff) for _ in range(cfg.moe_n_shared_experts)]
        )
        self.blocks = nn.ModuleList()
        for i in range(cfg.n_layers):
            layer_routed = nn.ModuleList(
                [MoEExpert(cfg.d_model, cfg.moe_expert_d_ff) for _ in range(cfg.moe_n_routed_experts)]
            )
            if (i % 2) == 0:
                self.blocks.append(Block(cfg, i, shared_experts, layer_routed))
            else:
                self.blocks.append(MambaBlock(cfg, i, shared_experts, layer_routed))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok.weight
        self.planner_ln: Optional[nn.LayerNorm] = None
        self.planner_proj: Optional[nn.Linear] = None
        self.planner_head: Optional[nn.Linear] = None
        self.planner_gate_bias: Optional[nn.Parameter] = None
        self.planner_mix: Optional[nn.Parameter] = None
        if bool(cfg.planner_enabled):
            self.planner_ln = nn.LayerNorm(cfg.d_model)
            self.planner_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.planner_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.planner_gate_bias = nn.Parameter(torch.tensor(float(cfg.planner_gate_init)))
            self.planner_mix = nn.Parameter(torch.tensor(float(cfg.planner_mix_init)))
        self.qstar_value_head = nn.Linear(cfg.d_model, 1, bias=True)
        self.pointer_q: Optional[nn.Linear] = None
        self.pointer_k: Optional[nn.Linear] = None
        self.pointer_gate: Optional[nn.Linear] = None
        if bool(cfg.pointer_enabled):
            pd = int(max(16, min(int(cfg.pointer_dim), int(cfg.d_model))))
            self.pointer_q = nn.Linear(cfg.d_model, pd, bias=False)
            self.pointer_k = nn.Linear(cfg.d_model, pd, bias=False)
            self.pointer_gate = nn.Linear(cfg.d_model, 1, bias=True)

        self._kv_k: List[Optional[torch.Tensor]] = [None] * cfg.n_layers
        self._kv_v: List[Optional[torch.Tensor]] = [None] * cfg.n_layers
        self._cache_len = 0
        self._cache_batch: Optional[int] = None
        self.apply(self._init_weights)
        if self.pointer_gate is not None and self.pointer_gate.bias is not None:
            nn.init.constant_(self.pointer_gate.bias, float(cfg.pointer_gate_init))
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok.weight

    def resize_token_embeddings(self, new_vocab_size: int) -> int:
        new_vocab_size = int(new_vocab_size)
        old_vocab_size = int(self.cfg.vocab_size)
        if new_vocab_size == old_vocab_size:
            return old_vocab_size

        device = self.tok.weight.device
        dtype = self.tok.weight.dtype
        copy_rows = min(old_vocab_size, new_vocab_size)

        new_tok = nn.Embedding(new_vocab_size, self.cfg.d_model).to(device=device, dtype=dtype)
        self._init_weights(new_tok)
        with torch.no_grad():
            new_tok.weight[:copy_rows].copy_(self.tok.weight[:copy_rows])
        self.tok = new_tok

        new_lm_head = nn.Linear(self.cfg.d_model, new_vocab_size, bias=False).to(device=device, dtype=dtype)
        self._init_weights(new_lm_head)
        if not bool(self.cfg.tie_embeddings):
            with torch.no_grad():
                new_lm_head.weight[:copy_rows].copy_(self.lm_head.weight[:copy_rows])
        self.lm_head = new_lm_head
        if self.cfg.tie_embeddings:
            self.lm_head.weight = self.tok.weight

        if self.planner_head is not None:
            planner_dtype = self.planner_head.weight.dtype
            new_planner_head = nn.Linear(self.cfg.d_model, new_vocab_size, bias=False).to(
                device=device,
                dtype=planner_dtype,
            )
            self._init_weights(new_planner_head)
            with torch.no_grad():
                new_planner_head.weight[:copy_rows].copy_(self.planner_head.weight[:copy_rows])
            self.planner_head = new_planner_head

        self.cfg.vocab_size = new_vocab_size
        return old_vocab_size

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @torch.no_grad()
    def reset_kv_cache(self):
        self._kv_k = [None] * self.cfg.n_layers
        self._kv_v = [None] * self.cfg.n_layers
        self._cache_len = 0
        self._cache_batch = None

    def _trim_cache_if_needed(self):
        if self._cache_len <= self.cfg.cache_max_len:
            return
        start = self._cache_len - self.cfg.cache_max_len
        for i in range(self.cfg.n_layers):
            if self._kv_k[i] is not None:
                if self._kv_k[i].dim() == 4 and self._kv_k[i].size(2) > 1:
                    self._kv_k[i] = self._kv_k[i][:, :, start:, :].contiguous()
                    self._kv_v[i] = self._kv_v[i][:, :, start:, :].contiguous()
        self._cache_len = self.cfg.cache_max_len

    def _encode(self, input_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        # RoPE handles position in attention; use token embeddings only.
        return self.tok(input_ids)

    def _planner_logits_and_gate(self, h: torch.Tensor, base_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = h.device
        if not bool(self.cfg.planner_enabled) or self.planner_proj is None or self.planner_head is None or self.planner_ln is None or self.planner_gate_bias is None:
            z = torch.tensor(0.0, device=device)
            return torch.zeros_like(base_logits), z, z

        planner_h = F.silu(self.planner_proj(self.planner_ln(h)))
        planner_logits = self.planner_head(planner_h)
        base_probs = F.softmax(base_logits.float(), dim=-1)
        entropy = -(base_probs * (base_probs + 1e-8).log()).sum(dim=-1).mean()
        entropy_norm = entropy / math.log(max(2, int(self.cfg.vocab_size)))
        surprise = entropy_norm - float(self.cfg.planner_entropy_center)
        gate = torch.sigmoid(self.planner_gate_bias + float(self.cfg.planner_surprise_scale) * surprise)
        floor = float(max(0.0, min(1.0, self.cfg.planner_gate_floor)))
        gate = floor + (1.0 - floor) * gate
        return planner_logits, gate, entropy_norm

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        use_kv_cache: bool = True,
        reset_cache: bool = False,
        compute_nll: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if reset_cache:
            self.reset_kv_cache()
        b, t = input_ids.shape
        if use_kv_cache:
            if self._cache_batch is None:
                self._cache_batch = b
            elif self._cache_batch != b:
                self.reset_kv_cache()
                self._cache_batch = b
        start_pos = self._cache_len if use_kv_cache else 0
        if start_pos + t > self.cfg.max_seq_len:
            if use_kv_cache:
                self.reset_kv_cache()
                start_pos = 0
            if t > self.cfg.max_seq_len:
                input_ids = input_ids[:, -self.cfg.max_seq_len :]
                t = input_ids.shape[1]

        h = self._encode(input_ids, start_pos)
        attn_mask = None if (use_kv_cache and self._cache_len > 0) else _causal_mask(t, input_ids.device)
        new_k = [None] * self.cfg.n_layers
        new_v = [None] * self.cfg.n_layers
        moe_aux_terms: List[torch.Tensor] = []
        moe_active_terms: List[torch.Tensor] = []
        router_z_terms: List[torch.Tensor] = []
        moe_drop_terms: List[torch.Tensor] = []
        router_entropy_terms: List[torch.Tensor] = []
        router_load_cv_terms: List[torch.Tensor] = []
        ttt_steps_terms: List[torch.Tensor] = []
        ttt_lr_terms: List[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            pk = self._kv_k[i] if (use_kv_cache and self._kv_k[i] is not None) else None
            pv = self._kv_v[i] if (use_kv_cache and self._kv_v[i] is not None) else None
            h, nk, nv, moe_aux, moe_active, router_z, moe_drop, router_ent, router_lcv = blk(
                h, attn_mask, pk, pv, use_kv_cache, start_pos
            )
            new_k[i] = nk
            new_v[i] = nv
            moe_aux_terms.append(moe_aux)
            moe_active_terms.append(moe_active)
            router_z_terms.append(router_z)
            moe_drop_terms.append(moe_drop)
            router_entropy_terms.append(router_ent)
            router_load_cv_terms.append(router_lcv)
            if isinstance(blk, MambaBlock):
                ttt_steps_terms.append(torch.tensor(float(blk.last_ttt_steps), device=h.device))
                ttt_lr_terms.append(torch.tensor(float(blk.last_ttt_lr), device=h.device))
        if use_kv_cache:
            self._kv_k = new_k
            self._kv_v = new_v
            self._cache_len = int(new_k[0].shape[2]) if new_k[0] is not None else 0
            self._trim_cache_if_needed()

        h = self.ln_f(h)
        base_logits = self.lm_head(h)
        planner_logits, planner_gate, planner_entropy = self._planner_logits_and_gate(h, base_logits)
        planner_mix = self.planner_mix if self.planner_mix is not None else torch.tensor(1.0, device=base_logits.device)
        logits = base_logits + planner_mix.to(dtype=base_logits.dtype) * planner_gate.to(dtype=base_logits.dtype) * planner_logits
        pointer_gate_mean = torch.tensor(0.0, device=logits.device)
        pointer_entropy = torch.tensor(0.0, device=logits.device)
        if bool(self.cfg.pointer_enabled) and self.pointer_q is not None and self.pointer_k is not None and self.pointer_gate is not None and (not use_kv_cache):
            qp = self.pointer_q(h)  # (B, T, P)
            kp = self.pointer_k(h)  # (B, T, P)
            scores = torch.matmul(qp, kp.transpose(-2, -1)) / math.sqrt(float(qp.size(-1)))
            c_mask = torch.tril(torch.ones((t, t), device=h.device, dtype=torch.bool)).view(1, t, t)
            scores = scores.masked_fill(~c_mask, -1e4)
            ptr_attn = F.softmax(scores, dim=-1)  # (B, T, T)
            ctx_ids = input_ids.unsqueeze(1).expand(-1, t, -1)  # (B, T, T)
            ptr_vocab = torch.zeros((b, t, self.cfg.vocab_size), device=h.device, dtype=ptr_attn.dtype)
            ptr_vocab.scatter_add_(2, ctx_ids, ptr_attn)

            gate = torch.sigmoid(self.pointer_gate(h)).to(dtype=ptr_vocab.dtype)  # (B, T, 1)
            vocab_probs = F.softmax(logits.float(), dim=-1).to(dtype=ptr_vocab.dtype)
            mix_probs = (1.0 - gate) * vocab_probs + gate * ptr_vocab
            logits = torch.log(mix_probs.clamp_min(1e-8)).to(dtype=base_logits.dtype)
            pointer_gate_mean = gate.mean().detach().to(device=logits.device)
            pointer_entropy = -(ptr_attn * (ptr_attn + 1e-8).log()).sum(dim=-1).mean().detach().to(device=logits.device)
        device = logits.device
        zero = torch.tensor(0.0, device=device)
        qstar_loss = zero
        q_target_mean = zero
        q_target_std = zero
        q_value_mean = zero
        q_value_last_batch = self.qstar_value_head(h[:, -1, :]).squeeze(-1)
        q_value_last = q_value_last_batch.mean()
        q_reward_mean = zero
        q_reward_std = zero
        q_values_seq = torch.zeros((b, max(0, t - 1)), device=device)

        if compute_nll and t > 1:
            pred = logits[:, :-1, :].contiguous()
            tgt = input_ids[:, 1:].contiguous()
            nll_mean = F.cross_entropy(pred.view(-1, self.cfg.vocab_size), tgt.view(-1))
            base_ce = F.cross_entropy(base_logits[:, :-1, :].contiguous().view(-1, self.cfg.vocab_size), tgt.view(-1))
            planner_ce = F.cross_entropy(planner_logits[:, :-1, :].contiguous().view(-1, self.cfg.vocab_size), tgt.view(-1))
            planner_gain = (base_ce - nll_mean).detach()
            planner_bias_norm = planner_logits.norm(dim=-1).mean()
            q_all = self.qstar_value_head(h).squeeze(-1)
            q_pred = q_all[:, :-1]
            token_nll = F.cross_entropy(pred.view(-1, self.cfg.vocab_size), tgt.view(-1), reduction="none").view(b, t - 1)
            rewards = -token_nll * float(self.cfg.qstar_reward_scale)
            gamma = float(self.cfg.qstar_gamma)
            if self.cfg.qstar_target_mode == "td0":
                q_next = q_all[:, 1:].detach()
                q_target = rewards + gamma * q_next
            else:
                running = torch.zeros((b,), device=device, dtype=rewards.dtype)
                q_target = torch.zeros_like(rewards)
                for ti in range(t - 2, -1, -1):
                    running = rewards[:, ti] + gamma * running
                    q_target[:, ti] = running
            q_target = q_target.detach()
            try:
                qstar_loss = F.smooth_l1_loss(q_pred, q_target, beta=max(1e-4, float(self.cfg.qstar_huber_beta)))
            except TypeError:
                qstar_loss = F.smooth_l1_loss(q_pred, q_target)
            q_target_mean = q_target.mean()
            q_target_std = q_target.std(unbiased=False)
            q_value_mean = q_pred.mean()
            q_values_seq = q_pred
            q_reward_mean = rewards.mean()
            q_reward_std = rewards.std(unbiased=False)
        else:
            nll_mean = zero
            base_ce = zero
            planner_ce = zero
            planner_gain = zero
            planner_bias_norm = zero

        dbg = {
            "nll_mean": nll_mean,
            "moe_aux": torch.stack(moe_aux_terms).mean() if len(moe_aux_terms) else zero,
            "moe_active": torch.stack(moe_active_terms).mean() if len(moe_active_terms) else zero,
            "router_z_loss": torch.stack(router_z_terms).mean() if len(router_z_terms) else zero,
            "moe_dropped_frac": torch.stack(moe_drop_terms).mean() if len(moe_drop_terms) else zero,
            "router_entropy": torch.stack(router_entropy_terms).mean() if len(router_entropy_terms) else zero,
            "router_load_cv": torch.stack(router_load_cv_terms).mean() if len(router_load_cv_terms) else zero,
            "planner_gate": planner_gate,
            "planner_entropy": planner_entropy,
            "planner_mix": planner_mix if isinstance(planner_mix, torch.Tensor) else torch.tensor(1.0, device=device),
            "planner_bias_norm": planner_bias_norm,
            "planner_ce": planner_ce,
            "base_ce": base_ce,
            "planner_gain": planner_gain,
            "qstar_loss": qstar_loss,
            "q_value_last": q_value_last,
            "q_value_last_batch": q_value_last_batch,
            "q_target_mean": q_target_mean,
            "q_target_std": q_target_std,
            "q_value_mean": q_value_mean,
            "q_values_seq": q_values_seq,
            "q_reward_mean": q_reward_mean,
            "q_reward_std": q_reward_std,
            "energy": torch.tensor(1.0, device=device),
            "plasticity_p": zero,
            "z": zero,
            "extreme_r": zero,
            "churn": zero,
            "write_alpha": zero,
            "write_tau": zero,
            "ttt_steps": torch.stack(ttt_steps_terms).mean() if len(ttt_steps_terms) else zero,
            "ttt_lr": torch.stack(ttt_lr_terms).mean() if len(ttt_lr_terms) else zero,
            "pointer_gate": pointer_gate_mean,
            "pointer_entropy": pointer_entropy,
            "stabilizing": zero,
            "critical": zero,
        }
        return logits, dbg

    @torch.no_grad()
    def save_checkpoint(self, path: str, optimizer_state: Optional[Dict], global_step: int, text_path: str):
        torch.save(
            {
                "format": "stable-v2",
                "cfg": asdict(self.cfg),
                "model_state": self.state_dict(),
                "optimizer_state": optimizer_state,
                "global_step": int(global_step),
                "text_path": str(text_path),
            },
            path,
        )
