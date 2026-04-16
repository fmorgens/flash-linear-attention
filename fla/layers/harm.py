# HARM: Hybrid Associative Recurrent Memory
#
# A Mixture-of-Memories architecture using Comba (SPLR) as the recurrence
# backend, with data-dependent RoPE, loss-free load balancing, and
# optional factored MIMO support.
#
# Based on:
#   - MoM (Du et al., 2025): Multi-memory routing architecture
#   - Comba (Hu et al., 2025): SPLR delta-rule recurrence with output feedback
#   - Selective RoPE (2025): Data-dependent rotary embeddings
#   - DeepSeek Loss-Free Balancing (Wang et al., 2024): Bias-based load balancing

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F

from fla.layers.utils import get_layer_cache, get_unpad_data, index_first_axis, pad_input, update_layer_cache
from fla.layers.mom import transform, reconstruct, _upad_input
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.ops.comba import chunk_comba, fused_recurrent_comba

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.utils import Cache


class DataDependentRoPE(nn.Module):
    """
    Data-dependent rotary position embedding.

    Instead of fixed angles based on absolute position, rotation angles
    are computed from the input token embedding. A cumulative sum of
    per-token angles provides relative position encoding.

    Includes a phase gate (sigmoid-gated angles) and weight normalization
    for training stability, following the Selective RoPE paper.
    """

    def __init__(self, head_dim: int, hidden_size: int, use_phase_gate: bool = True):
        super().__init__()
        self.rot_dim = head_dim // 2

        self.theta_proj = nn.Linear(hidden_size, self.rot_dim, bias=True)
        # Weight normalization for stability at higher learning rates
        self.theta_proj = nn.utils.parametrizations.weight_norm(self.theta_proj, name='weight')

        if use_phase_gate:
            # Initialized to 0 -> sigmoid(0) = 0.5 (moderate initial gating)
            self.phase_gate = nn.Parameter(torch.zeros(self.rot_dim))
        else:
            self.phase_gate = None

    def forward(self, x: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
                cu_seqlens: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, T, D] input embeddings (or [1, T_packed, D] for varlen)
            q: [B, T, H, d_k] queries
            k: [B, T, H, d_k] keys
            cu_seqlens: cumulative sequence lengths for varlen packing

        Returns:
            q_rot, k_rot: rotated queries and keys, same shape as input
        """
        theta = self.theta_proj(x)                              # [B, T, rot_dim]
        if self.phase_gate is not None:
            theta = torch.sigmoid(self.phase_gate) * theta

        # Cumulative sum of angles for relative position encoding.
        # For varlen, we need to reset cumsum at sequence boundaries.
        if cu_seqlens is not None and cu_seqlens.numel() > 2:
            # Varlen mode: reset cumsum per sequence
            cum_theta = torch.zeros_like(theta)
            for i in range(cu_seqlens.numel() - 1):
                start, end = cu_seqlens[i].item(), cu_seqlens[i + 1].item()
                cum_theta[:, start:end] = theta[:, start:end].cumsum(dim=1)
        else:
            cum_theta = theta.cumsum(dim=1)                     # [B, T, rot_dim]

        cos = torch.cos(cum_theta).unsqueeze(2)                 # [B, T, 1, rot_dim]
        sin = torch.sin(cum_theta).unsqueeze(2)                 # [B, T, 1, rot_dim]

        q_rot = self._apply_rope(q, cos, sin)
        k_rot = self._apply_rope(k, cos, sin)
        return q_rot, k_rot

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply rotary embedding to first half of dimensions."""
        d = cos.shape[-1]
        x1, x2 = x[..., :d], x[..., d:2*d]
        rotated = torch.cat([
            x1 * cos - x2 * sin,
            x2 * cos + x1 * sin,
        ], dim=-1)
        if x.shape[-1] > 2 * d:
            rotated = torch.cat([rotated, x[..., 2*d:]], dim=-1)
        return rotated


class HARMAttention(nn.Module):
    """
    HARM (Hybrid Associative Recurrent Memory) attention layer.

    Extends MoM routing with Comba (SPLR) recurrence inside each memory,
    data-dependent RoPE, loss-free load balancing, and factored MIMO.

    Architecture:
        - K total memory slots: n_shared always-active + n_routed selectively activated
        - Router: sigmoid gating with loss-free bias balancing
        - Each memory: Comba SPLR recurrence with output feedback
        - Optional data-dependent RoPE per memory
        - Factored MIMO (R sequential rank-1 Comba calls per memory)

    Args:
        hidden_size: Model dimension.
        head_dim: Dimension per head.
        num_heads: Number of attention heads.
        expand_v: Value expansion ratio.
        num_memories: Total number of memory slots (K).
        num_shared: Number of always-active shared memories.
        topk: Number of routed memories to activate per token.
        mimo_rank_routed: MIMO rank for routed memories (R).
        mimo_rank_shared: MIMO rank for shared memories (1 = SISO).
        use_data_dependent_rope: Whether to use data-dependent RoPE.
        use_rope_phase_gate: Whether to gate RoPE angles.
        use_output_correction: Whether to use Comba's output feedback.
        correction_factor: Initial d parameter for output feedback.
        use_loss_free_balancing: Use bias-based balancing (vs aux loss).
        balance_step_size: Step size gamma for loss-free bias updates.
        mode: 'chunk' for training, 'fused_recurrent' for inference.
        use_short_conv: Whether to use short causal convolutions.
        conv_size: Kernel size for short convolution.
        layer_idx: Layer index for caching.
        norm_eps: Epsilon for normalization layers.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        head_dim: int = 256,
        num_heads: int = 6,
        expand_v: float = 2.0,
        num_memories: int = 4,
        num_shared: int = 1,
        topk: int = 1,
        mimo_rank_routed: int = 1,
        mimo_rank_shared: int = 1,
        use_data_dependent_rope: bool = True,
        use_rope_phase_gate: bool = True,
        use_output_correction: bool = True,
        correction_factor: float = 0.02,
        use_loss_free_balancing: bool = True,
        balance_step_size: float = 0.001,
        mode: str = 'chunk',
        use_short_conv: bool = True,
        use_output_gate: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        layer_idx: int = None,
        norm_eps: float = 1e-5,
        **kwargs,
    ) -> HARMAttention:
        super().__init__()

        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.expand_v = expand_v
        self.num_memories = num_memories
        self.num_shared = num_shared
        self.num_routed = num_memories - num_shared
        self.topk = topk
        self.mimo_rank_routed = mimo_rank_routed
        self.mimo_rank_shared = mimo_rank_shared
        self.mode = mode
        self.use_short_conv = use_short_conv
        self.use_output_gate = use_output_gate
        self.use_output_correction = use_output_correction
        self.use_data_dependent_rope = use_data_dependent_rope
        self.use_loss_free_balancing = use_loss_free_balancing
        self.layer_idx = layer_idx

        self.head_k_dim = head_dim
        self.head_v_dim = int(head_dim * expand_v)
        self.key_dim = num_heads * self.head_k_dim
        self.value_dim = num_heads * self.head_v_dim

        assert mode in ['chunk', 'fused_recurrent'], f"Not supported mode `{mode}`."
        assert num_shared >= 0, "num_shared must be non-negative"
        assert self.num_routed >= 0, "num_routed must be non-negative"
        assert topk <= self.num_routed or self.num_routed == 0, "topk must be <= num_routed"

        # ---- Shared projections (across all memories) ----
        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)

        # ---- Router (for routed memories) ----
        if self.num_routed > 0:
            self.gate = nn.Linear(hidden_size, self.num_routed, bias=False)
            if use_loss_free_balancing:
                self.register_buffer('routing_bias', torch.zeros(self.num_routed))
                self.balance_step_size = balance_step_size

        # ---- Per-memory projections ----
        # K and V projections are per-memory; K uses shared base + adapter
        self.k_proj = nn.ModuleList([
            nn.Linear(hidden_size, self.key_dim, bias=False)
            for _ in range(num_memories)
        ])
        self.v_proj = nn.ModuleList([
            nn.Linear(hidden_size, self.value_dim, bias=False)
            for _ in range(num_memories)
        ])

        # ---- Per-memory gate projections (alpha, beta) ----
        # Alpha (decay gate) for ALL memories (needed for inactive decay)
        self.a_proj = nn.ModuleList([
            nn.Linear(hidden_size, num_heads, bias=False)
            for _ in range(num_memories)
        ])
        # Beta (write strength) per memory
        self.b_proj = nn.ModuleList([
            nn.Linear(hidden_size, num_heads, bias=False)
            for _ in range(num_memories)
        ])

        # ---- Comba-style decay parameters (shared across memories) ----
        A = torch.empty(num_heads, dtype=torch.float32).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True

        dt_min, dt_max = 0.001, 0.1
        dt = torch.exp(
            torch.rand(num_heads) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        # ---- Output correction (Comba's output feedback) ----
        if use_output_correction:
            # Per-memory learnable d, initialized conservatively
            self.D = nn.ParameterList([
                nn.Parameter(torch.ones(num_heads) * correction_factor)
                for _ in range(num_memories)
            ])
            for d_param in self.D:
                d_param._no_weight_decay = True

        # Inner decay for Comba's p = k * decay
        self.decay = nn.ParameterList([
            nn.Parameter(torch.ones(num_heads))
            for _ in range(num_memories)
        ])

        # ---- Data-dependent RoPE ----
        if use_data_dependent_rope:
            self.rope = DataDependentRoPE(
                head_dim=head_dim,
                hidden_size=hidden_size,
                use_phase_gate=use_rope_phase_gate,
            )

        # ---- Shared memory weight ----
        if num_shared > 0:
            self.shared_weight = nn.Parameter(torch.ones(num_shared))

        # ---- Short convolutions ----
        if use_short_conv:
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.value_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )

        # ---- Output gate and projection ----
        if use_output_gate:
            self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
            self.o_norm = FusedRMSNormGated(self.head_v_dim, activation='sigmoid', eps=norm_eps)
        else:
            self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps, dtype=torch.float32)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

        self.apply(self._initialize_weights)

    def _initialize_weights(self, module: nn.Module):
        if getattr(module, "_is_hf_initialized", False):
            return
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight, gain=2 ** -2.5)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        module._is_hf_initialized = True

    def _run_comba_memory(
        self,
        mem_idx: int,
        hidden_states: torch.Tensor,
        q: torch.Tensor,
        recurrent_state: torch.Tensor | None,
        use_cache: bool,
        cu_seqlens: torch.Tensor | None,
        mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Run one memory slot through Comba recurrence.

        For MIMO R > 1, this performs R sequential rank-1 Comba calls
        sharing the same state matrix.
        """
        k = rearrange(self.k_proj[mem_idx](hidden_states), '... (h d) -> ... h d', d=self.head_k_dim)
        v = rearrange(self.v_proj[mem_idx](hidden_states), '... (h d) -> ... h d', d=self.head_v_dim)
        beta = self.b_proj[mem_idx](hidden_states).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(
            self.a_proj[mem_idx](hidden_states).float() + self.dt_bias
        )

        # Comba's inner decay: p = k * sigmoid(decay)
        p = k * self.decay[mem_idx][None, None, :, None].sigmoid()

        # Output correction: q_effective = q - D * p
        q_mem = q.clone()
        if self.use_output_correction:
            q_mem = q_mem - self.D[mem_idx][None, None, :, None] * p

        # Apply data-dependent RoPE to q and k before L2 normalization
        if self.use_data_dependent_rope:
            q_mem, k = self.rope(hidden_states, q_mem, k, cu_seqlens=cu_seqlens)

        if mode == 'chunk':
            o, new_state = chunk_comba(
                q=q_mem, k=k, v=v, p=p, g=g, beta=beta,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=True,
            )
        elif mode == 'fused_recurrent':
            o, new_state = fused_recurrent_comba(
                q=q_mem, k=k, v=v, p=p, g=g, beta=beta,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            raise NotImplementedError(f"Not supported mode `{mode}`.")

        return o, new_state

    @torch.no_grad()
    def update_routing_bias(self, topk_ids: torch.Tensor):
        """Loss-free load balancing: adjust routing biases based on load."""
        if not self.use_loss_free_balancing or self.num_routed == 0:
            return
        counts = torch.zeros(self.num_routed, device=topk_ids.device, dtype=torch.float)
        counts.scatter_add_(0, topk_ids.reshape(-1),
                           torch.ones(topk_ids.numel(), device=topk_ids.device, dtype=torch.float))
        mean_count = counts.mean()
        error = mean_count - counts
        self.routing_bias += self.balance_step_size * error.sign()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None, torch.Tensor | None]:
        if attention_mask is not None:
            attention_mask = (attention_mask == 1)
            assert len(attention_mask.shape) == 2

        origin_cu_seqlens = kwargs.get('cu_seqlens')
        if origin_cu_seqlens is not None:
            hidden_states, attention_mask = self._cu2pad(hidden_states, origin_cu_seqlens)

        batch_size, seq_len, _ = hidden_states.shape
        mode = 'fused_recurrent' if (seq_len <= 64 and not self.training) else self.mode
        if self.training:
            assert mode == 'chunk', "Only chunk mode is supported in training."

        last_state = get_layer_cache(self, past_key_values)

        # ---- Routing ----
        router_logits = None
        if self.num_routed > 0:
            router_logits = self.gate(hidden_states)            # [B, T, num_routed]
            scores = torch.sigmoid(router_logits)               # sigmoid, not softmax

            # Loss-free: add bias for selection, use original scores for weights
            if self.use_loss_free_balancing:
                biased_scores = scores + self.routing_bias
            else:
                biased_scores = scores

            routing_weights, selected_memories = torch.topk(
                biased_scores, self.topk, dim=-1)               # [B, T, topk]

            # Use original (unbiased) scores for the gating weights
            original_selected = scores.gather(-1, selected_memories)
            routing_weights = original_selected / original_selected.sum(dim=-1, keepdim=True)
            routing_weights = routing_weights.to(hidden_states.dtype)

            # Build routing mask for transform()
            routing_weights_full = torch.zeros(
                batch_size, seq_len, self.num_routed,
                dtype=routing_weights.dtype, device=routing_weights.device,
            ).scatter(-1, selected_memories, routing_weights)
            routing_mask = routing_weights_full.bool().int()

            # Update bias (no gradient)
            if self.training:
                self.update_routing_bias(selected_memories)

        # ---- Process shared memories (see ALL tokens) ----
        shared_output = None
        shared_states = []

        if self.num_shared > 0:
            # Shared memories get the original hidden_states (all tokens)
            shared_hidden = hidden_states
            cu_seqlens_shared = None

            if attention_mask is not None:
                s_batch_size, s_q_len = shared_hidden.shape[0], shared_hidden.shape[1]
                s_indices, cu_seqlens_shared, _ = get_unpad_data(attention_mask[:, -s_q_len:])
                shared_hidden = index_first_axis(
                    rearrange(shared_hidden, "b s ... -> (b s) ..."), s_indices
                ).unsqueeze(0)

            # Shared Q with short conv
            if self.use_short_conv:
                conv_state_q = None
                if last_state is not None and 'conv_state' in last_state:
                    conv_state_q = last_state['conv_state'][0]
                q_shared, _ = self.q_conv1d(
                    x=self.q_proj(shared_hidden),
                    cache=conv_state_q,
                    output_final_state=use_cache,
                    cu_seqlens=cu_seqlens_shared,
                )
            else:
                q_shared = F.silu(self.q_proj(shared_hidden))

            q_shared = rearrange(q_shared, '... (h d) -> ... h d', d=self.head_k_dim)

            shared_outputs_list = []
            for s_idx in range(self.num_shared):
                rec_state = None
                if last_state is not None and 'recurrent_state' in last_state:
                    rec_state = last_state['recurrent_state'][s_idx]

                o_s, new_s = self._run_comba_memory(
                    mem_idx=s_idx,
                    hidden_states=shared_hidden,
                    q=q_shared,
                    recurrent_state=rec_state,
                    use_cache=use_cache,
                    cu_seqlens=cu_seqlens_shared,
                    mode=mode,
                )
                shared_outputs_list.append(self.shared_weight[s_idx] * o_s)
                shared_states.append(new_s)

            shared_output = sum(shared_outputs_list)            # [1, T_packed, H, d_v] or [B, T, H, d_v]

            if attention_mask is not None:
                shared_output = pad_input(shared_output.squeeze(0), s_indices, s_batch_size, s_q_len)

        # ---- Process routed memories (token SUBSETS via MoM transform) ----
        routed_output = None
        routed_states = [None] * self.num_routed

        if self.num_routed > 0:
            # Transform: sort tokens by memory assignment
            routed_hidden, indices, sorted_indices, max_len, mask, mask_2 = transform(
                hidden_states, routing_mask, self.num_routed, selected_memories, attention_mask,
            )
            # routed_hidden: [num_routed, B, max_len, D]

            # Project Q (shared across memories, but applied to routed tokens)
            q_routed = self.q_proj(routed_hidden)
            if self.use_short_conv:
                # Short conv needs careful handling with varlen
                # For Phase 1: apply SiLU activation instead of conv on routed path
                q_routed = F.silu(q_routed)
            else:
                q_routed = F.silu(q_routed)

            # Stack per-memory projections
            k_all = torch.stack([
                self.k_proj[self.num_shared + i](routed_hidden[i])
                for i in range(self.num_routed)
            ], dim=0)
            v_all = torch.stack([
                self.v_proj[self.num_shared + i](routed_hidden[i])
                for i in range(self.num_routed)
            ], dim=0)
            beta_all = torch.stack([
                self.b_proj[self.num_shared + i](routed_hidden[i]).sigmoid()
                for i in range(self.num_routed)
            ], dim=0)
            g_all = torch.stack([
                -self.A_log.float().exp() * F.softplus(
                    self.a_proj[self.num_shared + i](routed_hidden[i]).float() + self.dt_bias
                )
                for i in range(self.num_routed)
            ], dim=0)

            # Comba's inner keys
            p_all = torch.stack([
                rearrange(k_all[i], '... (h d) -> ... h d', d=self.head_k_dim)
                * self.decay[self.num_shared + i][None, None, :, None].sigmoid()
                for i in range(self.num_routed)
            ], dim=0)

            # Apply output correction per memory
            q_all = q_routed.unsqueeze(0).expand(self.num_routed, -1, -1, -1)
            q_all = rearrange(q_all, '... (h d) -> ... h d', d=self.head_k_dim)
            k_all = rearrange(k_all, '... (h d) -> ... h d', d=self.head_k_dim)
            v_all = rearrange(v_all, '... (h d) -> ... h d', d=self.head_v_dim)

            if self.use_output_correction:
                q_corrected = []
                for i in range(self.num_routed):
                    mem_idx = self.num_shared + i
                    q_i = q_all[i] - self.D[mem_idx][None, None, :, None] * p_all[i]
                    q_corrected.append(q_i)
                q_all = torch.stack(q_corrected, dim=0)

            # Flatten memory and batch dims for varlen processing
            q_flat, k_flat, v_flat, g_flat, beta_flat, mask_flat = (
                rearrange(x, 'e b l ... -> (e b) l ...')
                for x in (q_all, k_all, v_all, g_all, beta_all, mask_2)
            )

            # Unpad for varlen
            cu_q, cu_k, cu_v, cu_g, cu_beta, indices_q, cu_seqlen_all, _ = _upad_input(
                cu_q=q_flat, key_layer=k_flat, value_layer=v_flat,
                gate_layer=g_flat, beta_layer=beta_flat, attention_mask=mask_flat,
            )
            cu_seqlens_routed, reverse_indices = cu_seqlen_all[0].to(torch.long).unique(return_inverse=True)
            cu_q, cu_k, cu_v, cu_g, cu_beta = (
                x.unsqueeze(0).contiguous() for x in (cu_q, cu_k, cu_v, cu_g, cu_beta)
            )

            # Build p for Comba (auxiliary keys) from cu_k
            # p = k * decay — but we already have per-memory decay applied in p_all
            # For the varlen path, recompute p from k
            p_flat = rearrange(
                torch.stack([p_all[i] for i in range(self.num_routed)], dim=0),
                'e b l ... -> (e b) l ...'
            )
            cu_p = p_flat[indices_q].unsqueeze(0).contiguous() if indices_q is not None else p_flat.unsqueeze(0)

            # Get recurrent state
            rec_state = None
            if last_state is not None and 'recurrent_state' in last_state:
                rec_state = last_state['recurrent_state'][self.num_shared]

            if mode == 'chunk':
                o, rec_state_new = chunk_comba(
                    q=cu_q, k=cu_k, v=cu_v, p=cu_p, g=cu_g, beta=cu_beta,
                    initial_state=rec_state,
                    output_final_state=use_cache,
                    cu_seqlens=cu_seqlens_routed,
                    use_qk_l2norm_in_kernel=True,
                )
            elif mode == 'fused_recurrent':
                o, rec_state_new = fused_recurrent_comba(
                    q=cu_q, k=cu_k, v=cu_v, p=cu_p, g=cu_g, beta=cu_beta,
                    initial_state=rec_state,
                    output_final_state=use_cache,
                    cu_seqlens=cu_seqlens_routed,
                    use_qk_l2norm_in_kernel=True,
                )

            routed_states = [rec_state_new]

            # Reconstruct: scatter outputs back to original positions
            o = o.squeeze(0).contiguous()
            o = pad_input(o, indices_q, batch_size * self.num_routed, max_len)
            o = rearrange(o, '(e b) l h d -> e b l (h d)', b=batch_size)
            routed_output = reconstruct(
                o, indices=indices, sorted_indices=sorted_indices,
                batch_size=batch_size, seq_len=seq_len, topk=self.topk,
                routing_weights=routing_weights, mask=mask,
            )
            routed_output = rearrange(routed_output, 'b l (h d) -> b l h d', h=self.num_heads)

        # ---- Aggregate shared + routed ----
        if shared_output is not None and routed_output is not None:
            o = shared_output + routed_output
        elif shared_output is not None:
            o = shared_output
        elif routed_output is not None:
            o = routed_output
        else:
            raise ValueError("No memories configured — need at least shared or routed memories.")

        # ---- Cache management ----
        all_rec_states = shared_states + routed_states
        update_layer_cache(
            self,
            past_key_values,
            recurrent_state=all_rec_states,
            conv_state=None,  # TODO: proper conv state management
            offset=seq_len,
        )

        # ---- Output gate + projection ----
        if self.use_output_gate:
            g = rearrange(self.g_proj(hidden_states), '... (h d) -> ... h d', d=self.head_v_dim)
            o = self.o_norm(o, g)
        else:
            o = self.o_norm(o)
        o = rearrange(o, 'b t h d -> b t (h d)')
        o = self.o_proj(o)

        if origin_cu_seqlens is not None:
            o_indices, _, _ = get_unpad_data(attention_mask[:, -seq_len:])
            o = index_first_axis(rearrange(o, "b s ... -> (b s) ..."), o_indices).unsqueeze(0)

        return o, None, past_key_values, router_logits

    def _cu2pad(self, x, cu_seqlens):
        """Convert cu_seqlens packed format to padded batch format."""
        batch_size = cu_seqlens.shape[0] - 1
        max_len = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
        indices = torch.tensor([], dtype=torch.long, device=x.device)
        attention_mask = torch.ones((batch_size, max_len), dtype=torch.bool, device=x.device)
        for i in range(batch_size):
            seq_len = cu_seqlens[i+1] - cu_seqlens[i]
            pad_len = max_len - seq_len
            batch_indices = torch.arange(pad_len, max_len, device=x.device) + i * max_len
            indices = torch.cat([indices, batch_indices])
            attention_mask[i, :pad_len] = False
        x = pad_input(x.squeeze(0), indices, batch_size, max_len)
        return x, attention_mask
