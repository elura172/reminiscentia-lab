"""
Architecture-aware model adapter for `reminiscentia-lab` supporting Gemma 4
(`Gemma4ForConditionalGeneration` / `Gemma4ForCausalLM`) alongside backward
compatibility with Gemma 2/3 causal LMs.

Handles Gemma 4 architectural features transparently:
  1. Multimodal wrapper unwrapping (`model.model.language_model` + `config.get_text_config()`).
  2. Heterogeneous per-layer `head_dim` (`head_dim` on sliding layers vs. `global_head_dim` on full layers).
  3. Dual RoPE with layer-type dispatch (`sliding_attention` full RoPE vs. `full_attention` proportional RoPE).
  4. Cross-layer KV cache sharing (`num_kv_shared_layers` / `kv_sharing_modes`: `"store"` / `"reuse"` / `DummyLayer`),
     including surgical single-layer KV ablation on KV-shared consumer layers via `shared_kv_states` pre-hooks
     and isolation of un-targeted consumers when ablating a KV producer layer.
  5. `transformers >= 5.x` `cache` / `past_key_values` API compatibility and multi-EOS token handling.
"""

from __future__ import annotations

import copy
import gc
import inspect
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers.cache_utils import KVSharingDict
except ImportError:
    KVSharingDict = dict  # type: ignore[misc, assignment]

DEFAULT_MODEL_ID = "google/gemma-4-E2B"


def select_device(device: str | None = None) -> str:
    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_text_config(model):
    """Returns the text decoder config for both multimodal wrappers and plain causal LMs."""
    cfg = model.config
    if hasattr(cfg, "get_text_config"):
        return cfg.get_text_config()
    return getattr(cfg, "text_config", cfg)


def get_text_model(model):
    """Returns the underlying text transformer backbone owning `.layers` and `.rotary_emb`."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if hasattr(model, "layers"):
        return model
    raise AttributeError(f"Could not locate text backbone with `.layers` on {type(model).__name__}")


def get_decoder_layers(model):
    return get_text_model(model).layers


def get_lm_head(model):
    if hasattr(model, "lm_head") and model.lm_head is not None:
        return model.lm_head
    out_emb = model.get_output_embeddings()
    if out_emb is None:
        raise AttributeError(f"Could not locate output lm_head on {type(model).__name__}")
    return out_emb


def get_model_dtype(model) -> torch.dtype:
    return next(model.parameters()).dtype


def get_layer_types(model) -> list[str]:
    """Returns exact per-layer attention type (`sliding_attention` vs. `full_attention`)."""
    text_cfg = get_text_config(model)
    num_layers = int(text_cfg.num_hidden_layers)
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types is not None and len(layer_types) == num_layers:
        return list(layer_types)

    layers = get_decoder_layers(model)
    inferred = []
    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        lt = getattr(attn, "layer_type", None)
        if lt is not None:
            inferred.append(lt)
        elif getattr(attn, "is_sliding", None) is not None:
            inferred.append("sliding_attention" if attn.is_sliding else "full_attention")
        elif getattr(text_cfg, "sliding_window", None) is not None:
            # Gemma 2 alternating even=sliding, odd=full fallback
            inferred.append("sliding_attention" if (i % 2 == 0) else "full_attention")
        else:
            inferred.append("full_attention")
    return inferred


def get_layer_head_dim(model, layer_idx: int) -> int:
    """Returns the exact per-layer head_dim (differs across sliding vs. global layers in Gemma 4)."""
    layer = get_decoder_layers(model)[layer_idx]
    attn = layer.self_attn
    if hasattr(attn, "head_dim") and attn.head_dim is not None:
        return int(attn.head_dim)
    text_cfg = get_text_config(model)
    if hasattr(text_cfg, "per_layer_config"):
        try:
            lcfg = text_cfg.per_layer_config[layer_idx]
            if getattr(lcfg, "head_dim", None) is not None:
                return int(lcfg.head_dim)
        except Exception:
            pass
    return int(getattr(text_cfg, "head_dim", text_cfg.hidden_size // text_cfg.num_attention_heads))


def get_kv_sharing_modes(model) -> list[str | None]:
    """Returns per-layer KV sharing mode: None (independent), 'store' (producer), or 'reuse' (consumer)."""
    text_cfg = get_text_config(model)
    num_layers = int(text_cfg.num_hidden_layers)
    modes = getattr(text_cfg, "kv_sharing_modes", None)
    if modes is not None and len(modes) == num_layers:
        return list(modes)
    layers = get_decoder_layers(model)
    out: list[str | None] = []
    for layer in layers:
        attn = layer.self_attn
        if getattr(attn, "is_kv_shared_layer", False):
            out.append("reuse")
        elif getattr(attn, "store_full_length_kv", False):
            out.append("store")
        else:
            out.append(None)
    return out


def get_kv_producer_map(model) -> dict[str, int]:
    """Maps each layer_type ('sliding_attention', 'full_attention') to its KV-sharing producer layer index."""
    layer_types = get_layer_types(model)
    modes = get_kv_sharing_modes(model)
    producers: dict[str, int] = {}
    for idx, (lt, mode) in enumerate(zip(layer_types, modes)):
        if mode == "store":
            producers[lt] = idx
    return producers


def describe_architecture(model, model_id: str | None = None) -> dict[str, Any]:
    text_cfg = get_text_config(model)
    num_layers = int(text_cfg.num_hidden_layers)
    num_heads = int(text_cfg.num_attention_heads)
    layer_types = get_layer_types(model)
    kv_modes = get_kv_sharing_modes(model)
    head_dims = [get_layer_head_dim(model, i) for i in range(num_layers)]
    num_kv_shared = sum(1 for m in kv_modes if m == "reuse")

    return {
        "model_id": model_id or getattr(model.config, "_name_or_path", "unknown"),
        "model_class": type(model).__name__,
        "model_type": getattr(model.config, "model_type", "unknown"),
        "text_model_type": getattr(text_cfg, "model_type", "unknown"),
        "num_layers": num_layers,
        "num_attention_heads": num_heads,
        "total_heads": num_layers * num_heads,
        "hidden_size": int(text_cfg.hidden_size),
        "unique_head_dims": sorted(set(head_dims)),
        "sliding_layers": sum(1 for lt in layer_types if lt == "sliding_attention"),
        "full_layers": sum(1 for lt in layer_types if lt == "full_attention"),
        "num_kv_shared_layers": num_kv_shared,
        "first_kv_shared_layer_idx": num_layers - num_kv_shared,
        "kv_producer_by_type": get_kv_producer_map(model),
        "attention_k_eq_v": bool(getattr(text_cfg, "attention_k_eq_v", False)),
        "hidden_size_per_layer_input": int(getattr(text_cfg, "hidden_size_per_layer_input", 0) or 0),
        "enable_moe_block": bool(getattr(text_cfg, "enable_moe_block", False)),
        "final_logit_softcapping": getattr(text_cfg, "final_logit_softcapping", None),
    }


class CPUOffloadedEmbedding(nn.Module):
    """
    Host-RAM offloaded wrapper for Gemma 4's Per-Layer Embedding (PLE) table
    (`embed_tokens_per_layer`, e.g. 4.7 GB on google/gemma-4-E2B).

    Because PLE is a pure token-ID row lookup with zero matrix multiplication, keeping
    the table on CPU and moving only the tiny `[B, T, L * d_ple]` output slice to MPS/CUDA
    preserves bit-for-bit identical outputs while cutting active GPU memory in half.
    """

    def __init__(self, embedding_module: nn.Module):
        super().__init__()
        self.weight = nn.Parameter(embedding_module.weight.detach().to("cpu"), requires_grad=False)
        self.padding_idx = getattr(embedding_module, "padding_idx", None)
        scale = getattr(embedding_module, "scalar_embed_scale", None)
        if scale is None:
            buf = getattr(embedding_module, "embed_scale", None)
            scale = float(buf.item()) if buf is not None else 1.0
        self.scalar_embed_scale = float(scale)
        self.embed_scale_cpu = torch.tensor(scale, dtype=self.weight.dtype)

    def _apply(self, fn, recurse=True):
        # Keep the large PLE table pinned in host CPU memory when `.to(device)` is called on the parent model.
        return self

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        target_device = input_ids.device
        out = F.embedding(input_ids.to("cpu"), self.weight, padding_idx=self.padding_idx)
        if self.scalar_embed_scale != 1.0:
            out = out * self.embed_scale_cpu
        return out.to(device=target_device)


def optimize_gemma4_for_text_mps(model, offload_ple: bool = True, prune_multimodal: bool = True):
    """
    Frees unused vision/audio towers (~1.0 GB on E2B) for text-only experiments and offloads
    Gemma 4's Per-Layer Embedding table (~4.7 GB on E2B) to CPU RAM so the remaining ~4.6 GB
    decoder runs comfortably inside 16 GB Apple Silicon unified memory without Metal swap thrash.
    """
    if prune_multimodal and hasattr(model, "model"):
        wrapper = model.model
        for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            if getattr(wrapper, attr, None) is not None:
                setattr(wrapper, attr, None)
    if offload_ple:
        text_model = get_text_model(model)
        ple = getattr(text_model, "embed_tokens_per_layer", None)
        if ple is not None and not isinstance(ple, CPUOffloadedEmbedding):
            text_model.embed_tokens_per_layer = CPUOffloadedEmbedding(ple)
    gc.collect()
    return model


def load_model_and_tokenizer(
    model_id: str = DEFAULT_MODEL_ID,
    device: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    offload_ple_on_mps: bool = True,
):
    """Loads any Gemma 4 / Gemma 2 checkpoint in eager attention mode with architecture summary."""
    dev = select_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        attn_implementation="eager",
    )
    if dev == "mps" and offload_ple_on_mps:
        optimize_gemma4_for_text_mps(model, offload_ple=True, prune_multimodal=True)
    model = model.to(dev).eval()
    return model, tokenizer, dev


def get_eos_token_ids(tokenizer, model=None) -> set[int]:
    """Collects all EOS token IDs (handles int or list[int] on Gemma 4 instruct & base models)."""
    eos_ids: set[int] = set()
    sources = [getattr(tokenizer, "eos_token_id", None)]
    if model is not None:
        text_cfg = get_text_config(model)
        sources.append(getattr(text_cfg, "eos_token_id", None))
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            sources.append(getattr(gen_cfg, "eos_token_id", None))
    for src in sources:
        if isinstance(src, int):
            eos_ids.add(src)
        elif isinstance(src, (list, tuple, set)):
            for x in src:
                if isinstance(x, int):
                    eos_ids.add(x)
    return eos_ids


def get_output_cache(outputs):
    """Extracts the KV cache across transformers 5.x (`.cache`) and 4.x (`.past_key_values`)."""
    cache = getattr(outputs, "cache", None)
    if cache is not None:
        return cache
    return getattr(outputs, "past_key_values", None)


def _uses_cache_kwarg(model) -> bool:
    cached = getattr(model, "_reminiscentia_uses_cache_kwarg", None)
    if cached is not None:
        return cached
    params = inspect.signature(model.forward).parameters
    uses = "cache" in params
    setattr(model, "_reminiscentia_uses_cache_kwarg", uses)
    return uses


def cache_kwarg(model, cache) -> dict[str, Any]:
    """Returns `{'cache': cache}` on transformers 5.x or `{'past_key_values': cache}` on 4.x."""
    return {"cache": cache} if _uses_cache_kwarg(model) else {"past_key_values": cache}


def clone_cache(past_key_values):
    """Deep-clones a HuggingFace DynamicCache, skipping DummyLayer slots (keys is None)."""
    cloned = copy.deepcopy(past_key_values)
    for layer in cloned.layers:
        if getattr(layer, "keys", None) is not None:
            layer.keys = layer.keys.clone()
        if getattr(layer, "values", None) is not None:
            layer.values = layer.values.clone()
    return cloned


def get_kv_owning_layer_indices(cache) -> list[int]:
    """Returns indices of layers in `cache` that hold real (non-Dummy) key tensors."""
    return [i for i, layer in enumerate(cache.layers) if getattr(layer, "keys", None) is not None]


def get_mid_kv_layer_idx(cache) -> int:
    """Returns the midpoint layer index among KV-owning (non-shared) cache layers."""
    owning = get_kv_owning_layer_indices(cache)
    if not owning:
        raise RuntimeError("No populated KV-cache layers found in cache.")
    return owning[len(owning) // 2]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input (architecture-agnostic)."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def get_rope_cos_sin(
    model,
    seq_len: int,
    device,
    dtype: torch.dtype,
    layer_type: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes (cos, sin) rotary tensors of shape [1, 1, seq_len, layer_head_dim] for positions
    0..seq_len-1. Dispatches `layer_type` automatically for Gemma 4's dual / proportional RoPE.
    """
    rotary_emb = get_text_model(model).rotary_emb
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    dummy = torch.empty((1, seq_len, 1), device=device, dtype=dtype)

    params = inspect.signature(rotary_emb.forward).parameters
    if "layer_type" in params:
        lt = layer_type or get_layer_types(model)[0]
        cos, sin = rotary_emb(dummy, pos_ids, layer_type=lt)
    else:
        cos, sin = rotary_emb(dummy, pos_ids)
    return cos.unsqueeze(1), sin.unsqueeze(1)


def unrotate_rope(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Exact inverse of `apply_rope`: recovers pre-RoPE keys for both full RoPE and Gemma 4's
    proportional partial RoPE (where NoPE dimensions have cos=scaling, sin=0).
    """
    denom = (cos * cos + sin * sin).clamp(min=1e-12)
    return ((k * cos) - (rotate_half(k) * sin)) / denom


def apply_rope(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies forward rotary embedding: R(+theta) K = K * cos + rotate_half(K) * sin."""
    return (k * cos) + (rotate_half(k) * sin)


def ablate_kv_tensors(
    k: torch.Tensor,
    v: torch.Tensor,
    ablation_type: str,
    perm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies a KV ablation transform to prefix tensors (K, V) of shape [B, kv_heads, T, head_dim]."""
    dtype = k.dtype
    if ablation_type == "permute_naive":
        return k[:, :, perm, :].contiguous(), v[:, :, perm, :].contiguous()
    if ablation_type == "permute_rerotate":
        k_raw = unrotate_rope(k.float(), cos.float(), sin.float())
        k_moved = k_raw[:, :, perm, :]
        k_new = apply_rope(k_moved, cos.float(), sin.float()).to(dtype).contiguous()
        return k_new, v[:, :, perm, :].contiguous()
    if ablation_type == "permute_kv_decouple":
        return k.clone(), v[:, :, perm, :].contiguous()
    if ablation_type == "zero_content":
        k_z = k.clone()
        v_z = v.clone()
        k_z[:, :, 1:, :].zero_()
        v_z[:, :, 1:, :].zero_()
        return k_z, v_z
    raise ValueError(f"Unknown ablation_type: {ablation_type}")


class KVAblationContext:
    """
    Context manager for surgical KV-cache ablation across BOTH independent KV layers and
    Gemma 4 KV-shared consumer layers (`is_kv_shared_layer == True`).

    Guarantees exact per-layer isolation:
      - Non-shared target layers are ablated directly in the cloned `DynamicCache`.
      - Shared consumer layers in `target_layers` whose producer is NOT in `target_layers`
        receive an ablated copy of `shared_kv_states[layer_type]` (prefix `[0..prefill_len-1]`
        only, leaving newly decoded tokens intact) via a `self_attn` pre-hook.
      - Shared consumer layers NOT in `target_layers` whose producer IS in `target_layers`
        have their pristine prefix `[0..prefill_len-1]` restored via a `self_attn` pre-hook
        so producer ablation never leaks into un-targeted downstream consumers.
      - When both producer and consumer are in `target_layers`, the producer ablates once
        and the consumer inherits cleanly without double permutation.
    """

    def __init__(
        self,
        model,
        pristine_cache,
        ablation_type: str,
        target_layers: list[int],
        seed: int = 42,
    ):
        self.model = model
        self.pristine_cache = pristine_cache
        self.ablation_type = ablation_type
        self.target_layers = list(target_layers)
        self.seed = seed
        self.handles = []

        self.cache = clone_cache(pristine_cache)
        self.perm: torch.Tensor | None = None
        self._hook_specs: list[tuple[int, Any]] = []

        if ablation_type == "none" or not self.target_layers:
            return

        owning_layers = get_kv_owning_layer_indices(self.cache)
        if not owning_layers:
            raise RuntimeError("Cannot ablate an empty KV cache.")

        ref_layer = self.cache.layers[owning_layers[0]]
        prefill_len = int(ref_layer.keys.shape[2])
        device = ref_layer.keys.device
        dtype = ref_layer.keys.dtype

        gen = torch.Generator(device="cpu").manual_seed(seed)
        content_perm = torch.randperm(prefill_len - 1, generator=gen) + 1
        self.perm = torch.cat([torch.tensor([0]), content_perm]).to(device)

        layer_types = get_layer_types(model)
        kv_modes = get_kv_sharing_modes(model)
        producer_map = get_kv_producer_map(model)
        target_set = set(self.target_layers)

        # Precompute RoPE (cos, sin) per unique layer_type (sliding vs. full have distinct head_dim & theta)
        rope_by_type = {
            lt: get_rope_cos_sin(model, prefill_len, device, dtype, layer_type=lt)
            for lt in sorted(set(layer_types))
        }

        # 1. Directly ablate targeted non-shared (KV-owning) layers in the cloned DynamicCache
        for l_idx in self.target_layers:
            if kv_modes[l_idx] == "reuse":
                continue
            cache_layer = self.cache.layers[l_idx]
            if getattr(cache_layer, "keys", None) is None:
                continue
            lt = layer_types[l_idx]
            cos, sin = rope_by_type[lt]
            k_new, v_new = ablate_kv_tensors(
                cache_layer.keys, cache_layer.values, ablation_type, self.perm, cos, sin
            )
            cache_layer.keys = k_new
            cache_layer.values = v_new

        # 2. Wire surgical hooks for KV-shared consumer layers (Gemma 4 E2B/E4B)
        for l_idx, mode in enumerate(kv_modes):
            if mode != "reuse":
                continue
            lt = layer_types[l_idx]
            p_idx = producer_map.get(lt)
            if p_idx is None:
                continue

            consumer_targeted = l_idx in target_set
            producer_targeted = p_idx in target_set

            if consumer_targeted and not producer_targeted:
                cos, sin = rope_by_type[lt]
                hook = self._make_consumer_ablate_hook(
                    lt, prefill_len, ablation_type, self.perm, cos, sin
                )
                self._hook_specs.append((l_idx, hook))
            elif (not consumer_targeted) and producer_targeted:
                # Isolate un-targeted consumer from an ablated producer by restoring pristine prefix
                pristine_k = pristine_cache.layers[p_idx].keys.clone()
                pristine_v = pristine_cache.layers[p_idx].values.clone()
                hook = self._make_consumer_restore_hook(lt, prefill_len, pristine_k, pristine_v)
                self._hook_specs.append((l_idx, hook))

    @staticmethod
    def _make_consumer_ablate_hook(layer_type, prefill_len, ablation_type, perm, cos, sin):
        def pre_hook(module, args, kwargs):
            shared = kwargs.get("shared_kv_states")
            if shared is None or layer_type not in shared:
                return args, kwargs
            k_full, v_full = shared[layer_type]
            if k_full.shape[2] < prefill_len:
                return args, kwargs
            k_abl, v_abl = ablate_kv_tensors(
                k_full[:, :, :prefill_len, :],
                v_full[:, :, :prefill_len, :],
                ablation_type,
                perm,
                cos,
                sin,
            )
            if k_full.shape[2] > prefill_len:
                k_new = torch.cat([k_abl, k_full[:, :, prefill_len:, :]], dim=2)
                v_new = torch.cat([v_abl, v_full[:, :, prefill_len:, :]], dim=2)
            else:
                k_new, v_new = k_abl, v_abl
            patched = KVSharingDict(shared)
            patched[layer_type] = (k_new, v_new)
            new_kwargs = dict(kwargs)
            new_kwargs["shared_kv_states"] = patched
            return args, new_kwargs

        return pre_hook

    @staticmethod
    def _make_consumer_restore_hook(layer_type, prefill_len, pristine_k, pristine_v):
        def pre_hook(module, args, kwargs):
            shared = kwargs.get("shared_kv_states")
            if shared is None or layer_type not in shared:
                return args, kwargs
            k_full, v_full = shared[layer_type]
            if k_full.shape[2] < prefill_len:
                return args, kwargs
            pk = pristine_k.to(device=k_full.device, dtype=k_full.dtype)
            pv = pristine_v.to(device=v_full.device, dtype=v_full.dtype)
            if k_full.shape[2] > prefill_len:
                k_new = torch.cat([pk, k_full[:, :, prefill_len:, :]], dim=2)
                v_new = torch.cat([pv, v_full[:, :, prefill_len:, :]], dim=2)
            else:
                k_new, v_new = pk, pv
            patched = KVSharingDict(shared)
            patched[layer_type] = (k_new, v_new)
            new_kwargs = dict(kwargs)
            new_kwargs["shared_kv_states"] = patched
            return args, new_kwargs

        return pre_hook

    def __enter__(self):
        layers = get_decoder_layers(self.model)
        for l_idx, hook in self._hook_specs:
            h = layers[l_idx].self_attn.register_forward_pre_hook(hook, with_kwargs=True)
            self.handles.append(h)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def project_hidden_to_logits(model, h_vec: torch.Tensor) -> torch.Tensor:
    """Projects a residual vector through lm_head with architecture-aware final_logit_softcapping."""
    device = next(model.parameters()).device
    dtype = get_model_dtype(model)
    h_dev = h_vec.to(device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
    lm_head = get_lm_head(model)
    text_cfg = get_text_config(model)
    with torch.no_grad():
        logits = lm_head(h_dev)[0, 0, :].float().cpu()
        cap = getattr(text_cfg, "final_logit_softcapping", None)
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
    return logits


def get_busa_target_layers(num_layers: int, count: int = 6) -> list[int]:
    """
    Returns proportionally spaced mid-to-late layers (~54%..92% depth).
    Reproduces [14, 16, 18, 20, 22, 24] on 26-layer Gemma-2-2B and scales cleanly
    to 35-layer Gemma-4-E2B and 42-layer Gemma-4-E4B.
    """
    if num_layers == 26 and count == 6:
        return [14, 16, 18, 20, 22, 24]
    if num_layers == 26 and count == 5:
        return [14, 16, 18, 20, 22]
    start = max(0, int(round(0.54 * (num_layers - 1))))
    end = max(start, int(round(0.92 * (num_layers - 1))))
    if count <= 1 or start == end:
        return [end]
    vals = [int(round(start + i * (end - start) / (count - 1))) for i in range(count)]
    return sorted(set(min(max(v, 0), num_layers - 1) for v in vals))


def get_imum_depth_bands(num_layers: int) -> dict[str, range]:
    """Returns proportional Early / Mid / Late layer ranges for Imum trajectory summaries."""
    if num_layers == 26:
        return {
            "early": range(0, 6),
            "mid": range(10, 17),
            "late": range(19, 26),
        }
    e_end = max(1, int(round(0.23 * num_layers)))
    m_start = max(e_end, int(round(0.38 * num_layers)))
    m_end = max(m_start + 1, int(round(0.65 * num_layers)))
    l_start = max(m_end, int(round(0.73 * num_layers)))
    return {
        "early": range(0, e_end),
        "mid": range(m_start, min(m_end, num_layers)),
        "late": range(min(l_start, num_layers - 1), num_layers),
    }


def get_checkpoint_layers(num_layers: int) -> list[int]:
    """Returns 4 representative layers (~15%, 46%, 69%, 92% depth) for summary printouts."""
    if num_layers == 26:
        return [4, 12, 18, 24]
    fracs = (0.15, 0.46, 0.69, 0.92)
    return sorted(set(min(max(int(round(f * (num_layers - 1))), 0), num_layers - 1) for f in fracs))
