import warnings

from transformers.configuration_utils import PretrainedConfig


class HARMConfig(PretrainedConfig):
    """
    Configuration for HARM (Hybrid Associative Recurrent Memory).

    HARM extends MoM routing with Comba (SPLR) recurrence, data-dependent RoPE,
    loss-free load balancing, and optional factored MIMO support.
    """

    model_type = 'harm'
    keys_to_ignore_at_inference = ['past_key_values']

    def __init__(
        self,
        # Core model dimensions
        hidden_size: int = 2048,
        num_hidden_layers: int = 24,
        vocab_size: int = 32000,

        # Attention head config
        attn_mode: str = "chunk",
        head_dim: int = 256,
        num_heads: int = 6,
        expand_v: float = 2.0,

        # Memory routing config
        num_memories: int = 4,
        num_shared: int = 1,
        topk: int = 1,

        # MIMO config
        mimo_rank_routed: int = 1,
        mimo_rank_shared: int = 1,

        # Data-dependent RoPE
        use_data_dependent_rope: bool = True,
        use_rope_phase_gate: bool = True,

        # Comba recurrence config
        use_output_correction: bool = True,
        correction_factor: float = 0.02,
        use_short_conv: bool = True,
        use_output_gate: bool = True,
        conv_size: int = 4,

        # Loss-free load balancing
        use_loss_free_balancing: bool = True,
        balance_step_size: float = 0.001,
        aux_loss_scale: float = 0.0001,

        # MLP config
        hidden_ratio: int | None = 3,
        intermediate_size: int | None = None,
        hidden_act: str = "swish",

        # General
        max_position_embeddings: int = 2048,
        norm_eps: float = 1e-6,
        attn: dict | None = None,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        initializer_range: float = 0.02,
        fuse_norm: bool = True,
        fuse_swiglu: bool = True,
        fuse_cross_entropy: bool = True,
        fuse_linear_cross_entropy: bool = False,
        **kwargs,
    ):
        self.attn_mode = attn_mode
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.expand_v = expand_v

        self.num_memories = num_memories
        self.num_shared = num_shared
        self.topk = topk
        self.mimo_rank_routed = mimo_rank_routed
        self.mimo_rank_shared = mimo_rank_shared

        self.use_data_dependent_rope = use_data_dependent_rope
        self.use_rope_phase_gate = use_rope_phase_gate

        self.use_output_correction = use_output_correction
        self.correction_factor = correction_factor
        self.use_short_conv = use_short_conv
        self.use_output_gate = use_output_gate
        self.conv_size = conv_size

        self.use_loss_free_balancing = use_loss_free_balancing
        self.balance_step_size = balance_step_size
        self.aux_loss_scale = aux_loss_scale

        self.max_position_embeddings = max_position_embeddings
        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.num_hidden_layers = num_hidden_layers
        self.norm_eps = norm_eps
        self.attn = attn
        self.use_cache = use_cache
        self.initializer_range = initializer_range
        self.fuse_norm = fuse_norm
        self.fuse_swiglu = fuse_swiglu
        self.fuse_cross_entropy = fuse_cross_entropy
        self.fuse_linear_cross_entropy = fuse_linear_cross_entropy
        self.vocab_size = vocab_size

        if fuse_cross_entropy and fuse_linear_cross_entropy:
            raise ValueError(
                "`fuse_cross_entropy` and `fuse_linear_cross_entropy` cannot be True at the same time."
            )

        if attn is not None:
            if not isinstance(attn, dict):
                raise ValueError("attn must be a dictionary")
            if 'layers' not in attn:
                raise ValueError("Layer indices must be provided to initialize hybrid attention layers")
            if 'num_heads' not in attn:
                raise ValueError("Number of heads must be provided to initialize hybrid attention layers")
            attn['num_kv_heads'] = attn.get('num_kv_heads', attn['num_heads'])
            attn['qkv_bias'] = attn.get('qkv_bias', False)
            attn['window_size'] = attn.get('window_size', None)
            attn['rope_theta'] = attn.get('rope_theta', 10000.)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
