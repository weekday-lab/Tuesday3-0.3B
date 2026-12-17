"""configuration_minilm_v9_20261207 — V9-rebuild 的 HuggingFace 配置类。

model_type = "minilm_v9"，与 V8 的 "minilm_v8" 区分，避免 AutoConfig 串味。
本文件随模型导出目录一起分发，靠 config.json 的 auto_map 精确定位（文件名带日期）。

结构 = V9 主体（hidden1024 / 24L / GQA16-4 / QK-Norm / SwiGLU / H-Conn / RoPE1e6），
无 MTP（导出与训练都不含）。词表 Qwen 式预留制，33024。
"""
from __future__ import annotations

from transformers import PretrainedConfig

V9_EOT_ID = 32768
V9_VOCAB_SIZE = 33024
V9_RESERVED_START = V9_EOT_ID + 1                    # 32769
V9_RESERVED_SLOTS = V9_VOCAB_SIZE - V9_RESERVED_START  # 255


class MiniLMV9Config(PretrainedConfig):
    model_type = "minilm_v9"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = V9_VOCAB_SIZE,
        hidden_size: int = 1024,
        intermediate_size: int = 2816,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 4,
        head_dim: int = 64,
        max_position_embeddings: int = 4096,
        rope_theta: float = 1_000_000.0,
        hidden_act: str = "silu",
        rms_norm_eps: float = 1e-6,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        attention_bias: bool = False,
        mlp_bias: bool = False,
        use_qk_norm: bool = True,
        use_hyper_connections: bool = True,
        hc_num_streams: int = 2,
        tie_word_embeddings: bool = False,
        use_cache: bool = True,
        bos_token_id: int = 2,
        eos_token_id: int = 3,
        pad_token_id: int = 0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.hidden_act = hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.use_qk_norm = use_qk_norm
        self.use_hyper_connections = use_hyper_connections
        self.hc_num_streams = hc_num_streams
        self.use_cache = use_cache

        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError("num_attention_heads 必须能被 num_key_value_heads 整除（GQA）")
        if head_dim * num_attention_heads != hidden_size:
            raise ValueError("head_dim * num_attention_heads 必须等于 hidden_size")

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
