"""Gemma / Gemma-2 / Gemma-4 architecture mapping."""
from gguf_inspector.arch.base import StandardBlkMapping


class GemmaMapping(StandardBlkMapping):
    _layer_patterns = {
        "attention_q": "attn_q.weight",
        "attention_k": "attn_k.weight",
        "attention_v": "attn_v.weight",
        "attention_output": "attn_output.weight",
        "ffn_gate": "ffn_gate.weight",
        "ffn_up": "ffn_up.weight",
        "ffn_down": "ffn_down.weight",
        # Gemma-specific norm and gate tensors
        "attention_norm": "attn_norm.weight",
        "attention_q_norm": "attn_q_norm.weight",
        "attention_k_norm": "attn_k_norm.weight",
        "ffn_norm": "ffn_norm.weight",
        "post_attention_norm": "post_attention_norm.weight",
        "post_ffw_norm": "post_ffw_norm.weight",
        "post_norm": "post_norm.weight",
        "inp_gate": "inp_gate.weight",
        "proj": "proj.weight",
        "layer_output_scale": "layer_output_scale.weight",
    }
    _global_patterns = {
        "embed_tokens": "token_embd.weight",
        "output_norm": "output_norm.weight",
        "output_weight": "output.weight",
        "rope_freqs": "rope_freqs.weight",
        # Gemma-4 has per-layer global projections
        "per_layer_model_proj": "per_layer_model_proj.weight",
        "per_layer_proj_norm": "per_layer_proj_norm.weight",
        "per_layer_token_embd": "per_layer_token_embd.weight",
    }
