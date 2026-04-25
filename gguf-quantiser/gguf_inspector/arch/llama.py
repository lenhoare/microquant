"""LLaMA architecture mapping."""
from gguf_inspector.arch.base import StandardBlkMapping


class LlamaMapping(StandardBlkMapping):
    _layer_patterns = {
        "attention_q": "attn_q.weight",
        "attention_k": "attn_k.weight",
        "attention_v": "attn_v.weight",
        "attention_output": "attn_output.weight",
        "ffn_gate": "ffn_gate.weight",
        "ffn_up": "ffn_up.weight",
        "ffn_down": "ffn_down.weight",
    }
    _global_patterns = {
        "embed_tokens": "token_embd.weight",
        "output_norm": "output_norm.weight",
        "output_weight": "output.weight",
        "rope_freqs": "rope_freqs.weight",
    }
