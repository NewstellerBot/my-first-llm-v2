"""Batched KV-cached JAX inference engine with safe in-loop Python tool execution."""

import argparse
import ast
import copy
import functools
import io
import json
import math
import re
import textwrap
import time
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from bpe import Tokenizer
from model import (
    ATTENTION_BACKENDS,
    DEFAULT_ENGRAM_SLOTS,
    DEFAULT_STREAMS,
    ENGRAM_BLOCK_KEYS,
    HEAD_WIDTH_MULTIPLE,
    MHC_ATTN_PREFIX,
    MHC_BLOCK_KEYS,
    MHC_MLP_PREFIX,
    MIN_ROTATING_PAIRS,
    NORM_EPS,
    NORM_PRECISION,
    SCORE_CAP,
    SCORE_PRECISION,
    apply_engram,
    build_engram_canon_map,
    engram_hashes,
    engram_hashes_from_triples,
    engram_layer_indices,
    linear,
    load,
    mhc_combine,
    mhc_params,
    mhc_pre,
    mlp,
    norm,
    rotary_table,
    rotate,
)
from tokenize_data import BOS
from train import (
    CONFIG_FILE,
    FLASH_BACKEND,
    FLASH_CONTEXT_MULTIPLE,
    FLASH_PRECISION,
    GPU_PLATFORM,
    INDEX_TYPE,
    PRECISIONS,
    WEIGHTS_FILE,
    fail,
)

# Parameter names for top-level weights and per-block stacked weights.
TOP_PARAM_KEYS = ("embedding", "embedding_gain", "head_gain", "head", "head_bias")
MATRIX_TOP_KEYS = frozenset({"embedding", "head"})
SCORE_TOP_KEYS = frozenset({"head_bias"})
BLOCK_PARAM_KEYS = (
    "attention_gain",
    "query",
    "query_bias",
    "key",
    "key_bias",
    "value",
    "value_bias",
    "output",
    "output_bias",
    "mlp_gain",
    "expand",
    "expand_bias",
    "shrink",
    "shrink_bias",
)
MATRIX_BLOCK_KEYS = frozenset({"query", "key", "value", "output", "expand", "shrink"})
# Config keys required to instantiate the inference engine or run the CLI.
MODEL_SETTINGS = ("vocab_size", "num_heads", "rotary_base", "attention_scale")
CLI_SETTINGS = ("vocab_size", "context_len", "num_heads", "rotary_base", "attention_scale")
# Attention masking, prefill bucketing, padding, and loss-mask constants.
MASK_NEG_INF = -1e30
PREFILL_MIN_BUCKET = 16
MIN_PREFILL_LEN = 1
BUCKET_GROWTH_FACTOR = 2
PAD_TOKEN_ID = 0
DUMMY_PROMPT_LEN = 1
DUMMY_POSITION = 0
MASK_MODEL = 1
MASK_TOOL = 0
GREEDY_TEMPERATURE = 0.0
DONATED_CACHE_ARGS = (2, 3)
# Special token names for in-loop Python tool execution.
PYTHON_START = "<|python_start|>"
PYTHON_END = "<|python_end|>"
OUTPUT_START = "<|output_start|>"
OUTPUT_END = "<|output_end|>"
TOOL_TOKEN_NAMES = (PYTHON_START, PYTHON_END, OUTPUT_START, OUTPUT_END)
# Safe Python tool execution limits and formatting.
DEFAULT_MAX_TOOL_CALLS = 4
TOOL_TIMEOUT_S = 1.0
MAX_TOOL_OUTPUT_CHARS = 256
MAX_TOOL_CODE_CHARS = 4096
MAX_TOOL_STEPS = 10000
TICK_TIME_CHECK_MASK = 255
MAX_POW_EXPONENT = 1000
MAX_MOD_POW_EXP = 1000000
MAX_INT_BITS = 4096
MAX_INT_DIGITS = 1000
MAX_SHIFT = 1000
MAX_SEQ_LEN = 10000
MAX_RANGE_LEN = 10000
MAX_FACTORIAL = 1000
MAX_COMB_N = 10000
FLOAT_FORMAT = ".12g"
FORMAT_WIDTH_PATTERN = re.compile(r"\d+")
# AST validation rules and internal helper names for the Python sandbox.
PRIVATE_PREFIX = "_"
THROWAWAY_NAME = "_"
INTERNAL_TICK = "_tick"
INTERNAL_POW = "_safe_pow"
INTERNAL_MULT = "_safe_mult"
INTERNAL_LSHIFT = "_safe_lshift"
INTERNAL_RESULT = "_last_expr_result"
TOOL_FILENAME = "<python_tool>"
FORBIDDEN_ATTRS = frozenset(
    {
        "format",
        "format_map",
        "to_bytes",
        "from_bytes",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "tb_frame",
        "tb_next",
        "func_globals",
        "func_code",
    }
)
FORBIDDEN_ATTR_PREFIXES = ("gi_", "cr_", "ag_", "f_", "tb_", "func_")
SAFE_IMPORT_MODULES = frozenset({"math", "fractions"})
SAFE_MATH_IMPORT_NAMES = frozenset(
    {
        "sqrt",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "log",
        "log2",
        "log10",
        "exp",
        "pi",
        "e",
        "fabs",
        "ceil",
        "floor",
        "factorial",
        "gcd",
        "lcm",
        "comb",
        "perm",
        "isqrt",
        "pow",
    }
)
SAFE_FRACTIONS_IMPORT_NAMES = frozenset({"Fraction"})
ALLOWED_AST_NODES = (
    ast.Module,
    ast.Import,
    ast.ImportFrom,
    ast.alias,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.If,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.FunctionDef,
    ast.Return,
    ast.Assert,
    ast.BoolOp,
    ast.NamedExpr,
    ast.BinOp,
    ast.UnaryOp,
    ast.Lambda,
    ast.IfExp,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.Compare,
    ast.Call,
    ast.FormattedValue,
    ast.JoinedStr,
    ast.Constant,
    ast.Attribute,
    ast.Subscript,
    ast.Starred,
    ast.Name,
    ast.List,
    ast.Tuple,
    ast.Slice,
    ast.Load,
    ast.Store,
    ast.comprehension,
    ast.arguments,
    ast.arg,
    ast.keyword,
    ast.And,
    ast.Or,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.MatMult,
    ast.Div,
    ast.Mod,
    ast.Pow,
    ast.LShift,
    ast.RShift,
    ast.BitOr,
    ast.BitXor,
    ast.BitAnd,
    ast.FloorDiv,
    ast.Invert,
    ast.Not,
    ast.UAdd,
    ast.USub,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
)
# CLI mode switches and output separator.
TOOL_ON = "on"
TOOL_OFF = "off"
TOOL_MODES = (TOOL_ON, TOOL_OFF)
SEPARATOR = "-" * 80


@dataclass
class GenerationResult:
    """Per-sequence output with generated tokens, RL loss mask, tool call logs, and finish flag."""

    generated_ids: list[int]
    generated_mask: list[int]
    tool_calls: list[tuple[str, bool, str]]
    finished: bool

    def __getitem__(self, key):
        """Allow dict-style field access alongside attribute access."""
        return getattr(self, key)


def stack_params(params, dtype=None):
    """Split params into top-level arrays and stacked (num_layers, ...) block arrays for layer loops."""
    missing_top = [name for name in TOP_PARAM_KEYS if name not in params]
    if missing_top:
        raise ValueError(f"params missing top-level keys: {', '.join(missing_top)}")
    blocks = params.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("params['blocks'] must be a non-empty list")
    has_mhc = any(key in blocks[0] for key in MHC_BLOCK_KEYS)
    expected_block_keys = BLOCK_PARAM_KEYS + MHC_BLOCK_KEYS if has_mhc else BLOCK_PARAM_KEYS
    for idx, block in enumerate(blocks):
        missing_block = [name for name in expected_block_keys if name not in block]
        if missing_block:
            raise ValueError(f"params['blocks'][{idx}] missing keys: {', '.join(missing_block)}")

    target_dtype = jnp.dtype(dtype) if dtype is not None else None
    top_params = {}
    for name in TOP_PARAM_KEYS:
        arr = jnp.asarray(params[name])
        if target_dtype is not None:
            if name in MATRIX_TOP_KEYS:
                arr = arr.astype(target_dtype)
            elif name in SCORE_TOP_KEYS:
                arr = arr.astype(SCORE_PRECISION)
            else:
                arr = arr.astype(NORM_PRECISION)
        top_params[name] = arr

    block_params = {}
    for name in expected_block_keys:
        stacked = jnp.stack([jnp.asarray(block[name]) for block in blocks], axis=0)
        if target_dtype is not None:
            stacked = stacked.astype(target_dtype if name in MATRIX_BLOCK_KEYS else NORM_PRECISION)
        block_params[name] = stacked

    engram_blocks = params.get("engram_blocks")
    if engram_blocks:
        for idx, eblock in enumerate(engram_blocks):
            missing_eb = [name for name in ENGRAM_BLOCK_KEYS if name not in eblock]
            if missing_eb:
                raise ValueError(f"params['engram_blocks'][{idx}] missing keys: {', '.join(missing_eb)}")
        for name in ENGRAM_BLOCK_KEYS:
            stacked = jnp.stack([jnp.asarray(eblock[name]) for eblock in engram_blocks], axis=0)
            if target_dtype is not None:
                stacked = stacked.astype(target_dtype)
            top_params[f"engram_{name}"] = stacked
    return top_params, block_params


def _gained(x, gain):
    """Normalize x and scale each channel by gain in full precision, matching model.py."""
    return (norm(x.astype(NORM_PRECISION)) * gain.astype(NORM_PRECISION)).astype(x.dtype)


def _project_heads(x, weight, bias, num_heads):
    """Apply a linear projection and reshape the last axis into (num_heads, head_width)."""
    batch, length, _ = x.shape
    return linear(x, weight, bias).reshape(batch, length, num_heads, -1)


def _project_head(x, top_params, dtype):
    """Project hidden states to softcapped vocabulary logits in SCORE_PRECISION."""
    scores = (
        jnp.matmul(
            _gained(x, top_params["head_gain"]),
            top_params["head"].astype(dtype),
            preferred_element_type=SCORE_PRECISION,
        )
        + top_params["head_bias"].astype(SCORE_PRECISION)
    )
    return SCORE_CAP * scores * jax.lax.rsqrt(jnp.square(scores) + SCORE_CAP**2)


def _engram_layer_lookup(num_layers):
    """Build an int32 array mapping each transformer layer index to its Engram slot index or -1."""
    mapping = np.full((num_layers,), -1, dtype=np.int32)
    for slot_idx, layer_idx in enumerate(engram_layer_indices(num_layers)):
        mapping[layer_idx] = slot_idx
    return jnp.asarray(mapping, dtype=jnp.int32)


def _apply_layer_engram(carry_x, layer_idx, hash_ids, top_params, layer_map):
    """Apply the Engram memory module when layer_idx is an Engram layer, otherwise return carry_x."""
    slot_idx = layer_map[layer_idx]

    def do_engram(x_in):
        eblock = {name: top_params[f"engram_{name}"][slot_idx] for name in ENGRAM_BLOCK_KEYS}
        return apply_engram(x_in, hash_ids, eblock)

    return jax.lax.cond(slot_idx >= 0, do_engram, lambda x_in: x_in, carry_x)


def make_prefill_fn(num_heads, head_width, max_len, dtype, backend, attention_scale, engram_canon=None):
    """Build a JIT-compiled prefill kernel returning (k_cache, v_cache, last_logits)."""
    compute_dtype = jnp.dtype(dtype)

    @jax.jit
    def prefill_fn(top_params, block_params, prompt_ids, prompt_lens, cos_all, sin_all):
        """Prefill a padded prompt batch into a static KV cache and return last-token logits."""
        if prompt_ids.ndim != 2:
            raise ValueError(f"expected 2D prompt_ids, got shape {prompt_ids.shape}")
        batch_size, prompt_len = prompt_ids.shape
        if prompt_len <= 0 or prompt_len > max_len:
            raise ValueError(f"prompt_len {prompt_len} must be in 1..{max_len}")
        if backend == FLASH_BACKEND and prompt_len % FLASH_CONTEXT_MULTIPLE:
            raise ValueError(f"backend {backend!r} requires even prompt_len, got {prompt_len}")
        if prompt_lens.shape != (batch_size,):
            raise ValueError(f"prompt_lens shape {prompt_lens.shape} does not match batch {batch_size}")

        num_layers = block_params["attention_gain"].shape[0]
        has_mhc = f"{MHC_ATTN_PREFIX}_b_pre" in block_params
        num_streams = int(block_params[f"{MHC_ATTN_PREFIX}_b_pre"].shape[1]) if has_mhc else DEFAULT_STREAMS
        has_engram = "engram_table" in top_params
        engram_slots = int(top_params["engram_table"].shape[2]) if has_engram else DEFAULT_ENGRAM_SLOTS
        engram_map = _engram_layer_lookup(num_layers) if has_engram else None
        engram_hash_ids = engram_hashes(prompt_ids, engram_slots, engram_canon) if has_engram else None
        cos_p = cos_all[:prompt_len]
        sin_p = sin_all[:prompt_len]
        x = _gained(top_params["embedding"][prompt_ids].astype(compute_dtype), top_params["embedding_gain"])
        if has_mhc:
            x = jnp.broadcast_to(x[:, :, None, :], (batch_size, prompt_len, num_streams, x.shape[-1]))
        k_cache = jnp.zeros((num_layers, batch_size, max_len, num_heads, head_width), dtype=compute_dtype)
        v_cache = jnp.zeros((num_layers, batch_size, max_len, num_heads, head_width), dtype=compute_dtype)

        def prefill_layer(layer_idx, carry):
            """Run one transformer block over the prompt and write its keys and values into cache."""
            carry_x, k_c, v_c = carry
            if has_engram:
                carry_x = _apply_layer_engram(carry_x, layer_idx, engram_hash_ids, top_params, engram_map)
            block = jax.tree.map(lambda arr: arr[layer_idx], block_params)
            if has_mhc:
                h_pre, h_post, h_res = mhc_params(block, carry_x, MHC_ATTN_PREFIX)
                attn_in = mhc_pre(carry_x, h_pre)
            else:
                attn_in = carry_x
            x_in = _gained(attn_in, block["attention_gain"])
            q = rotate(norm(_project_heads(x_in, block["query"], block["query_bias"], num_heads)), cos_p, sin_p)
            k = rotate(norm(_project_heads(x_in, block["key"], block["key_bias"], num_heads)), cos_p, sin_p)
            v = _project_heads(x_in, block["value"], block["value_bias"], num_heads)
            mixed = jax.nn.dot_product_attention(
                q, k, v, scale=attention_scale, is_causal=True, implementation=backend
            )
            k_c = jax.lax.dynamic_update_slice(k_c, k[None], (layer_idx, 0, 0, 0, 0))
            v_c = jax.lax.dynamic_update_slice(v_c, v[None], (layer_idx, 0, 0, 0, 0))
            attn_out = linear(mixed.reshape(attn_in.shape), block["output"], block["output_bias"])
            if has_mhc:
                carry_x = mhc_combine(carry_x, attn_out, h_res, h_post)
                h_pre, h_post, h_res = mhc_params(block, carry_x, MHC_MLP_PREFIX)
                mlp_out = mlp(block, _gained(mhc_pre(carry_x, h_pre), block["mlp_gain"]))
                carry_x = mhc_combine(carry_x, mlp_out, h_res, h_post)
            else:
                carry_x = carry_x + attn_out
                carry_x = carry_x + mlp(block, _gained(carry_x, block["mlp_gain"]))
            return carry_x, k_c, v_c

        x, k_cache, v_cache = jax.lax.fori_loop(0, num_layers, prefill_layer, (x, k_cache, v_cache))
        if has_mhc:
            x = jnp.mean(x.astype(NORM_PRECISION), axis=-2).astype(compute_dtype)
        last_hidden = x[jnp.arange(batch_size), prompt_lens - 1]
        last_logits = _project_head(last_hidden, top_params, compute_dtype)
        return k_cache, v_cache, last_logits

    return prefill_fn


def _decode_logits(
    top_params,
    block_params,
    k_cache,
    v_cache,
    token_ids,
    positions,
    cos_all,
    sin_all,
    num_heads,
    head_width,
    max_len,
    compute_dtype,
    attention_scale,
    neg_inf,
    prev_tokens=None,
    engram_canon=None,
):
    """Run one KV-cached decode step via fori_loop with in-place cache updates and return logits."""
    if token_ids.ndim != 1:
        raise ValueError(f"expected 1D token_ids, got shape {token_ids.shape}")
    batch_size = token_ids.shape[0]
    if positions.shape != (batch_size,):
        raise ValueError(f"expected positions of shape ({batch_size},), got {positions.shape}")
    num_layers = block_params["attention_gain"].shape[0]
    expected_cache = (num_layers, batch_size, max_len, num_heads, head_width)
    if k_cache.shape != expected_cache or v_cache.shape != expected_cache:
        raise ValueError(f"expected KV cache shape {expected_cache}, got k={k_cache.shape}, v={v_cache.shape}")
    if k_cache.dtype != compute_dtype or v_cache.dtype != compute_dtype:
        raise ValueError(f"expected KV cache dtype {compute_dtype}, got k={k_cache.dtype}, v={v_cache.dtype}")

    has_mhc = f"{MHC_ATTN_PREFIX}_b_pre" in block_params
    num_streams = int(block_params[f"{MHC_ATTN_PREFIX}_b_pre"].shape[1]) if has_mhc else DEFAULT_STREAMS
    has_engram = "engram_table" in top_params
    if has_engram:
        engram_slots = int(top_params["engram_table"].shape[2])
        engram_map = _engram_layer_lookup(num_layers)
        if prev_tokens is None:
            prev2 = jnp.zeros((batch_size, 1), dtype=INDEX_TYPE)
            prev1 = jnp.zeros((batch_size, 1), dtype=INDEX_TYPE)
        else:
            prev2 = prev_tokens[:, 0:1]
            prev1 = prev_tokens[:, 1:2]
        cur_tok = token_ids[:, None]
        if engram_canon is not None:
            c2 = jnp.where(positions[:, None] >= 2, engram_canon[prev2], jnp.zeros_like(prev2))
            c1 = jnp.where(positions[:, None] >= 1, engram_canon[prev1], jnp.zeros_like(prev1))
            c0 = engram_canon[cur_tok]
        else:
            c2 = jnp.where(positions[:, None] >= 2, prev2, jnp.zeros_like(prev2))
            c1 = jnp.where(positions[:, None] >= 1, prev1, jnp.zeros_like(prev1))
            c0 = cur_tok
        engram_hash_ids = engram_hashes_from_triples(c2, c1, c0, engram_slots)
    else:
        engram_map = None
        engram_hash_ids = None
    cos_step = cos_all[positions][:, None, :, :]
    sin_step = sin_all[positions][:, None, :, :]
    batch_idx = jnp.arange(batch_size)
    valid_mask = (jnp.arange(max_len)[None, :] <= positions[:, None])[:, None, None, :]
    x = _gained(
        top_params["embedding"][token_ids][:, None, :].astype(compute_dtype),
        top_params["embedding_gain"],
    )
    if has_mhc:
        x = jnp.broadcast_to(x[:, :, None, :], (batch_size, 1, num_streams, x.shape[-1]))

    def decode_layer(layer_idx, carry):
        """Update one layer's KV cache slot in-place and run masked single-query attention plus MLP."""
        carry_x, k_c, v_c = carry
        if has_engram:
            carry_x = _apply_layer_engram(carry_x, layer_idx, engram_hash_ids, top_params, engram_map)
        block = jax.tree.map(lambda arr: arr[layer_idx], block_params)
        if has_mhc:
            h_pre, h_post, h_res = mhc_params(block, carry_x, MHC_ATTN_PREFIX)
            attn_in = mhc_pre(carry_x, h_pre)
        else:
            attn_in = carry_x
        x_in = _gained(attn_in, block["attention_gain"])
        q = rotate(norm(_project_heads(x_in, block["query"], block["query_bias"], num_heads)), cos_step, sin_step)
        k = rotate(norm(_project_heads(x_in, block["key"], block["key_bias"], num_heads)), cos_step, sin_step)
        v = _project_heads(x_in, block["value"], block["value_bias"], num_heads)
        k_c = k_c.at[layer_idx, batch_idx, positions].set(k[:, 0], unique_indices=True, indices_are_sorted=True)
        v_c = v_c.at[layer_idx, batch_idx, positions].set(v[:, 0], unique_indices=True, indices_are_sorted=True)
        k_layer = k_c[layer_idx]
        attn_logits = (
            jnp.einsum("bqhd,bkhd->bhqk", q, k_layer, preferred_element_type=NORM_PRECISION)
            * attention_scale
        )
        attn_logits = jnp.where(valid_mask, attn_logits, neg_inf)
        attn_weights = jax.nn.softmax(attn_logits, axis=-1).astype(compute_dtype)
        v_layer = v_c[layer_idx]
        mixed = jnp.einsum(
            "bhqk,bkhd->bqhd", attn_weights, v_layer, preferred_element_type=NORM_PRECISION
        ).astype(compute_dtype)
        attn_out = linear(mixed.reshape(attn_in.shape), block["output"], block["output_bias"])
        if has_mhc:
            carry_x = mhc_combine(carry_x, attn_out, h_res, h_post)
            h_pre, h_post, h_res = mhc_params(block, carry_x, MHC_MLP_PREFIX)
            mlp_out = mlp(block, _gained(mhc_pre(carry_x, h_pre), block["mlp_gain"]))
            carry_x = mhc_combine(carry_x, mlp_out, h_res, h_post)
        else:
            carry_x = carry_x + attn_out
            carry_x = carry_x + mlp(block, _gained(carry_x, block["mlp_gain"]))
        return carry_x, k_c, v_c

    x, k_cache, v_cache = jax.lax.fori_loop(0, num_layers, decode_layer, (x, k_cache, v_cache))
    if has_mhc:
        x = jnp.mean(x.astype(NORM_PRECISION), axis=-2).astype(compute_dtype)
    logits = _project_head(x[:, 0, :], top_params, compute_dtype)
    return k_cache, v_cache, logits


def _sample_from_logits(logits, key, temperature, top_k):
    """Sample one token id per batch row without allocating an extra full-vocab float32 tensor."""
    vocab_size = logits.shape[-1]
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
        raise ValueError(f"top_k must be an integer, got {top_k!r}")
    top_k = int(top_k)
    if not 1 <= top_k <= vocab_size:
        raise ValueError(f"top_k must be in 1..{vocab_size}, got {top_k}")

    temperature_f32 = jnp.asarray(temperature, dtype=SCORE_PRECISION)

    def greedy(_):
        return jnp.argmax(logits, axis=-1).astype(INDEX_TYPE)

    def top_k_sample(_):
        top_vals, top_idx = jax.lax.top_k(logits, top_k)
        choice = jax.random.categorical(key, top_vals.astype(SCORE_PRECISION) / temperature_f32, axis=-1)
        return jnp.take_along_axis(top_idx, choice[:, None], axis=-1)[:, 0].astype(INDEX_TYPE)

    return jax.lax.cond(temperature_f32 == GREEDY_TEMPERATURE, greedy, top_k_sample, operand=None)


def make_decode_fn(num_heads, head_width, max_len, dtype, attention_scale, engram_canon=None):
    """Build a JIT-compiled single-token decode kernel with in-place KV cache donation."""
    compute_dtype = jnp.dtype(dtype)
    neg_inf = jnp.asarray(MASK_NEG_INF, dtype=NORM_PRECISION)

    @functools.partial(jax.jit, donate_argnums=DONATED_CACHE_ARGS)
    def decode_fn(top_params, block_params, k_cache, v_cache, token_ids, positions, cos_all, sin_all, prev_tokens=None):
        """Advance each batch sequence by one token at its own cache position and return next logits."""
        return _decode_logits(
            top_params,
            block_params,
            k_cache,
            v_cache,
            token_ids,
            positions,
            cos_all,
            sin_all,
            num_heads,
            head_width,
            max_len,
            compute_dtype,
            attention_scale,
            neg_inf,
            prev_tokens=prev_tokens,
            engram_canon=engram_canon,
        )

    return decode_fn


def make_decode_sample_fn(num_heads, head_width, max_len, dtype, attention_scale, engram_canon=None):
    """Build a JIT-compiled fused decode-and-sample kernel with in-place KV cache donation."""
    compute_dtype = jnp.dtype(dtype)
    neg_inf = jnp.asarray(MASK_NEG_INF, dtype=NORM_PRECISION)

    @functools.partial(jax.jit, donate_argnums=DONATED_CACHE_ARGS, static_argnames=("top_k",))
    def decode_sample_fn(
        top_params,
        block_params,
        k_cache,
        v_cache,
        token_ids,
        positions,
        cos_all,
        sin_all,
        rng_key,
        temperature,
        top_k,
        prev_tokens=None,
    ):
        """Advance each batch sequence by one token in-place and sample the next token ids on device."""
        k_cache, v_cache, logits = _decode_logits(
            top_params,
            block_params,
            k_cache,
            v_cache,
            token_ids,
            positions,
            cos_all,
            sin_all,
            num_heads,
            head_width,
            max_len,
            compute_dtype,
            attention_scale,
            neg_inf,
            prev_tokens=prev_tokens,
            engram_canon=engram_canon,
        )
        next_tokens = _sample_from_logits(logits, rng_key, temperature, top_k)
        return k_cache, v_cache, next_tokens

    return decode_sample_fn


@functools.partial(jax.jit, static_argnames=("top_k",))
def sample_tokens(logits, key, temperature, top_k):
    """Sample one token id per batch row using argmax when temperature is zero or top-k sampling."""
    return _sample_from_logits(logits, key, temperature, top_k)


def _check_identifier(name):
    """Reject private and dunder identifiers while permitting standalone throwaway underscore."""
    if name.startswith(PRIVATE_PREFIX) and name != THROWAWAY_NAME:
        raise ValueError(f"forbidden identifier: {name!r}")


def _validate_ast(tree):
    """Verify every AST node is in the safe whitelist with no private names or dangerous formats."""
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_AST_NODES):
            raise ValueError(f"forbidden syntax: {type(node).__name__}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in SAFE_IMPORT_MODULES:
                    raise ValueError(f"forbidden import: {alias.name!r}")
                if alias.asname is not None:
                    _check_identifier(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module not in SAFE_IMPORT_MODULES:
                raise ValueError(f"forbidden import from: {node.module!r}")
            allowed_names = SAFE_MATH_IMPORT_NAMES if node.module == "math" else SAFE_FRACTIONS_IMPORT_NAMES
            for alias in node.names:
                if alias.name == "*" and node.module == "math":
                    continue
                if alias.name not in allowed_names:
                    raise ValueError(f"forbidden import name: {node.module}.{alias.name}")
                if alias.asname is not None:
                    _check_identifier(alias.asname)
        elif isinstance(node, ast.Name):
            _check_identifier(node.id)
        elif isinstance(node, ast.arg):
            _check_identifier(node.arg)
        elif isinstance(node, ast.FunctionDef):
            _check_identifier(node.name)
            if node.decorator_list:
                raise ValueError("decorators are not allowed")
        elif isinstance(node, ast.keyword) and node.arg is not None:
            _check_identifier(node.arg)
        elif isinstance(node, ast.Attribute):
            if (
                node.attr.startswith(PRIVATE_PREFIX)
                or node.attr in FORBIDDEN_ATTRS
                or node.attr.startswith(FORBIDDEN_ATTR_PREFIXES)
            ):
                raise ValueError(f"forbidden attribute: {node.attr!r}")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, int) and node.value.bit_length() > MAX_INT_BITS:
                raise ValueError("integer literal too large")
            if isinstance(node.value, (str, bytes)) and len(node.value) > MAX_SEQ_LEN:
                raise ValueError("string literal too large")
        elif isinstance(node, ast.FormattedValue) and node.format_spec is not None:
            if not isinstance(node.format_spec, ast.JoinedStr):
                raise ValueError("dynamic format specifiers are not allowed")
            for part in node.format_spec.values:
                if not isinstance(part, ast.Constant) or not isinstance(part.value, str):
                    raise ValueError("dynamic format specifiers are not allowed")
                for match in FORMAT_WIDTH_PATTERN.findall(part.value):
                    if int(match) > MAX_TOOL_OUTPUT_CHARS:
                        raise ValueError("format width too large")


def _to_load(node):
    """Deep-copy an assignment target AST node with Load context for safe AugAssign lowering."""
    copied = copy.deepcopy(node)
    for sub in ast.walk(copied):
        if hasattr(sub, "ctx"):
            sub.ctx = ast.Load()
    return copied


def _make_tick_call():
    """Construct an AST call expression for the sandbox step counter."""
    return ast.Call(func=ast.Name(id=INTERNAL_TICK, ctx=ast.Load()), args=[], keywords=[])


class _SandboxTransformer(ast.NodeTransformer):
    """Inject step counters into loops/functions/comprehensions and guard pow/mult/lshift ops."""

    def visit_Import(self, node):
        stmts = []
        for alias in node.names:
            if alias.name == "math" and alias.asname is not None:
                stmts.append(
                    ast.Assign(
                        targets=[ast.Name(id=alias.asname, ctx=ast.Store())],
                        value=ast.Name(id="math", ctx=ast.Load()),
                    )
                )
        return stmts if stmts else ast.Pass()

    def visit_ImportFrom(self, node):
        stmts = []
        for alias in node.names:
            if alias.name == "*":
                continue
            target = alias.asname if alias.asname is not None else alias.name
            if node.module == "math":
                val = ast.Attribute(value=ast.Name(id="math", ctx=ast.Load()), attr=alias.name, ctx=ast.Load())
            else:
                val = ast.Name(id=alias.name, ctx=ast.Load())
            stmts.append(ast.Assign(targets=[ast.Name(id=target, ctx=ast.Store())], value=val))
        return stmts if stmts else ast.Pass()

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.Call(func=ast.Name(id=INTERNAL_POW, ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        if isinstance(node.op, ast.Mult):
            return ast.Call(func=ast.Name(id=INTERNAL_MULT, ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        if isinstance(node.op, ast.LShift):
            return ast.Call(
                func=ast.Name(id=INTERNAL_LSHIFT, ctx=ast.Load()), args=[node.left, node.right], keywords=[]
            )
        return node

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        helper = None
        if isinstance(node.op, ast.Pow):
            helper = INTERNAL_POW
        elif isinstance(node.op, ast.Mult):
            helper = INTERNAL_MULT
        elif isinstance(node.op, ast.LShift):
            helper = INTERNAL_LSHIFT
        if helper is None:
            return node
        call = ast.Call(
            func=ast.Name(id=helper, ctx=ast.Load()),
            args=[_to_load(node.target), node.value],
            keywords=[],
        )
        return ast.Assign(targets=[node.target], value=call)

    def visit_For(self, node):
        self.generic_visit(node)
        node.body.insert(0, ast.Expr(value=_make_tick_call()))
        return node

    def visit_While(self, node):
        self.generic_visit(node)
        node.body.insert(0, ast.Expr(value=_make_tick_call()))
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.body.insert(0, ast.Expr(value=_make_tick_call()))
        return node

    def visit_Lambda(self, node):
        self.generic_visit(node)
        pair = ast.Tuple(elts=[_make_tick_call(), node.body], ctx=ast.Load())
        node.body = ast.Subscript(value=pair, slice=ast.Constant(value=1), ctx=ast.Load())
        return node

    def visit_comprehension(self, node):
        self.generic_visit(node)
        node.ifs.insert(0, _make_tick_call())
        return node


def _safe_pow(base, exp, mod=None):
    """Compute base**exp with strict exponent and bit-length bounds to prevent DoS."""
    if not isinstance(base, (int, float, complex, Fraction)) or not isinstance(exp, (int, float, complex, Fraction)):
        raise TypeError("unsupported operand types for pow")
    if mod is not None:
        if not (isinstance(base, int) and isinstance(exp, int) and isinstance(mod, int)):
            raise TypeError("modular pow requires integer arguments")
        if mod == 0:
            raise ValueError("pow modulus cannot be zero")
        if abs(exp) > MAX_MOD_POW_EXP or base.bit_length() > MAX_INT_BITS or mod.bit_length() > MAX_INT_BITS:
            raise ValueError("modular power arguments too large")
        return pow(base, exp, mod)
    if isinstance(exp, complex):
        if abs(exp) > MAX_POW_EXPONENT:
            raise ValueError("exponent too large")
        return base**exp
    if abs(exp) > MAX_POW_EXPONENT:
        raise ValueError("exponent too large")
    if isinstance(base, int) and isinstance(exp, int) and exp > 0:
        if base not in (-1, 0, 1) and exp * max(1, base.bit_length()) > MAX_INT_BITS:
            raise ValueError("power result too large")
    elif isinstance(base, Fraction) and isinstance(exp, int):
        max_bits = max(base.numerator.bit_length(), base.denominator.bit_length())
        if abs(exp) * max_bits > MAX_INT_BITS:
            raise ValueError("power result too large")
    return base**exp


def _safe_mult(left, right):
    """Multiply numbers or sequences with strict length and integer bit-width bounds."""
    if isinstance(left, (str, bytes, list, tuple)) and isinstance(right, int):
        if len(left) * max(0, right) > MAX_SEQ_LEN:
            raise ValueError("sequence repetition too large")
    elif isinstance(right, (str, bytes, list, tuple)) and isinstance(left, int):
        if len(right) * max(0, left) > MAX_SEQ_LEN:
            raise ValueError("sequence repetition too large")
    elif isinstance(left, int) and isinstance(right, int):
        if left.bit_length() + right.bit_length() > MAX_INT_BITS:
            raise ValueError("integer product too large")
    return left * right


def _safe_lshift(left, right):
    """Left-shift integers while capping shift width and result bit length."""
    if isinstance(left, int) and isinstance(right, int):
        if right < 0:
            raise ValueError("negative shift count")
        if right > MAX_SHIFT or left.bit_length() + right > MAX_INT_BITS:
            raise ValueError("shift result too large")
    return left << right


def _safe_range(*args):
    """Return a range object while rejecting ranges longer than MAX_RANGE_LEN."""
    result = range(*args)
    if len(result) > MAX_RANGE_LEN:
        raise ValueError(f"range length exceeds {MAX_RANGE_LEN}")
    return result


def _safe_factorial(n):
    """Compute math.factorial with an upper bound on n."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 0 or n > MAX_FACTORIAL:
        raise ValueError(f"factorial argument must be an int in 0..{MAX_FACTORIAL}")
    return math.factorial(n)


def _safe_comb(n, k):
    """Compute math.comb with bounds on n and result bit length."""
    if not isinstance(n, int) or not isinstance(k, int) or n < 0 or k < 0 or n > MAX_COMB_N:
        raise ValueError(f"comb arguments out of allowed range 0..{MAX_COMB_N}")
    result = math.comb(n, k)
    if result.bit_length() > MAX_INT_BITS:
        raise ValueError("comb result too large")
    return result


def _safe_perm(n, k=None):
    """Compute math.perm with bounds on n and result bit length."""
    if not isinstance(n, int) or n < 0 or n > MAX_FACTORIAL:
        raise ValueError(f"perm n must be an int in 0..{MAX_FACTORIAL}")
    if k is not None and (not isinstance(k, int) or k < 0 or k > n):
        raise ValueError(f"perm k must be an int in 0..{n}")
    result = math.perm(n) if k is None else math.perm(n, k)
    if result.bit_length() > MAX_INT_BITS:
        raise ValueError("perm result too large")
    return result


def _safe_lcm(*args):
    """Compute math.lcm with a bound on result bit length."""
    result = math.lcm(*args)
    if result.bit_length() > MAX_INT_BITS:
        raise ValueError("lcm result too large")
    return result


def _safe_int(value=0, base=None):
    """Convert to int while rejecting excessively long digit strings."""
    if isinstance(value, (str, bytes, bytearray)) and len(value) > MAX_INT_DIGITS:
        raise ValueError(f"int input exceeds {MAX_INT_DIGITS} characters")
    result = int(value) if base is None else int(value, base)
    if result.bit_length() > MAX_INT_BITS:
        raise ValueError("integer value too large")
    return result


def _format_tool_value(val):
    """Format a Python expression result cleanly without IEEE-754 trailing float noise."""
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return format(val, FLOAT_FORMAT)
    if isinstance(val, Fraction):
        return str(val)
    if isinstance(val, str):
        return val
    return repr(val)


class _ReadOnlyNamespace:
    """Immutable attribute container for preloaded safe math functions and constants."""

    def __init__(self, entries):
        object.__setattr__(self, "_entries", dict(entries))

    def __getattr__(self, name):
        entries = object.__getattribute__(self, "_entries")
        if name in entries:
            return entries[name]
        raise AttributeError(f"math has no attribute {name!r}")

    def __setattr__(self, name, value):
        raise AttributeError("math namespace is read-only")

    def __delattr__(self, name):
        raise AttributeError("math namespace is read-only")


def _make_safe_math_namespace():
    """Build a read-only namespace exposing only safe preloaded math functions and constants."""
    return _ReadOnlyNamespace(
        {
            "sqrt": math.sqrt,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "asin": math.asin,
            "acos": math.acos,
            "atan": math.atan,
            "log": math.log,
            "log2": math.log2,
            "log10": math.log10,
            "exp": math.exp,
            "pi": math.pi,
            "e": math.e,
            "fabs": math.fabs,
            "ceil": math.ceil,
            "floor": math.floor,
            "factorial": _safe_factorial,
            "gcd": math.gcd,
            "lcm": _safe_lcm,
            "comb": _safe_comb,
            "perm": _safe_perm,
            "isqrt": math.isqrt,
            "pow": _safe_pow,
        }
    )


SAFE_MATH = _make_safe_math_namespace()
SAFE_BASE_GLOBALS = {
    "__builtins__": {},
    "math": SAFE_MATH,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "exp": math.exp,
    "pi": math.pi,
    "e": math.e,
    "fabs": math.fabs,
    "ceil": math.ceil,
    "floor": math.floor,
    "factorial": _safe_factorial,
    "gcd": math.gcd,
    "lcm": _safe_lcm,
    "comb": _safe_comb,
    "perm": _safe_perm,
    "isqrt": math.isqrt,
    "pow": _safe_pow,
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "int": _safe_int,
    "float": float,
    "str": str,
    "bool": bool,
    "len": len,
    "range": _safe_range,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "set": set,
    "sorted": sorted,
    "reversed": reversed,
    "enumerate": enumerate,
    "zip": zip,
    "divmod": divmod,
    "all": all,
    "any": any,
    "Fraction": Fraction,
    INTERNAL_POW: _safe_pow,
    INTERNAL_MULT: _safe_mult,
    INTERNAL_LSHIFT: _safe_lshift,
}


def run_python_tool(code, timeout_s=TOOL_TIMEOUT_S):
    """Execute short Python math code in a fast AST-validated sandbox and return (ok, output)."""
    if not isinstance(code, str):
        raise TypeError(f"code must be a str, got {type(code).__name__}")
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s}")

    cleaned = textwrap.dedent(code).strip()
    if not cleaned:
        return True, ""
    if len(cleaned) > MAX_TOOL_CODE_CHARS:
        return False, f"error: code exceeds {MAX_TOOL_CODE_CHARS} characters"[:MAX_TOOL_OUTPUT_CHARS]

    try:
        tree = ast.parse(cleaned, filename=TOOL_FILENAME, mode="exec")
        _validate_ast(tree)
        tree = _SandboxTransformer().visit(tree)
        capture_expr = bool(tree.body) and isinstance(tree.body[-1], ast.Expr)
        if capture_expr:
            tree.body[-1] = ast.Assign(
                targets=[ast.Name(id=INTERNAL_RESULT, ctx=ast.Store())],
                value=tree.body[-1].value,
            )
        ast.fix_missing_locations(tree)
        compiled = compile(tree, TOOL_FILENAME, "exec")
    except Exception as exc:
        return False, f"error: {exc}"[:MAX_TOOL_OUTPUT_CHARS]

    steps = 0
    deadline = time.monotonic() + timeout_s
    stdout_buf = io.StringIO()
    printed_chars = 0

    def _tick():
        """Count sandbox loop/function steps and abort on step-budget or wall-clock limit."""
        nonlocal steps
        steps += 1
        if steps > MAX_TOOL_STEPS:
            raise RuntimeError("step limit exceeded")
        if (steps & TICK_TIME_CHECK_MASK) == 0 and time.monotonic() > deadline:
            raise TimeoutError("execution timed out")
        return True

    def _safe_print(*args, sep=" ", end="\n"):
        """Capture printed output into a bounded buffer."""
        nonlocal printed_chars
        if printed_chars > MAX_TOOL_OUTPUT_CHARS:
            return
        text = sep.join(str(arg) for arg in args) + end
        remaining = MAX_TOOL_OUTPUT_CHARS + 1 - printed_chars
        if remaining > 0:
            chunk = text[:remaining]
            stdout_buf.write(chunk)
            printed_chars += len(chunk)

    env = dict(SAFE_BASE_GLOBALS)
    env["__builtins__"] = {}
    env["print"] = _safe_print
    env[INTERNAL_TICK] = _tick

    try:
        exec(compiled, env, env)
    except Exception as exc:
        return False, f"error: {exc}"[:MAX_TOOL_OUTPUT_CHARS]

    stdout_text = stdout_buf.getvalue().rstrip("\n")
    last_val = env.get(INTERNAL_RESULT) if capture_expr else None
    if stdout_text and last_val is not None:
        output = f"{stdout_text}\n{_format_tool_value(last_val)}"
    elif stdout_text:
        output = stdout_text
    elif last_val is not None:
        output = _format_tool_value(last_val)
    else:
        output = ""
    return True, output[:MAX_TOOL_OUTPUT_CHARS]


def python_tool_token_ids(tokenizer):
    """Return (python_start, python_end, output_start, output_end) special token ids."""
    missing = [name for name in TOOL_TOKEN_NAMES if name not in tokenizer.special_tokens]
    if missing:
        raise ValueError(f"tokenizer is missing Python tool tokens: {', '.join(missing)}")
    return tuple(tokenizer.special_tokens[name] for name in TOOL_TOKEN_NAMES)


def _prefill_length(max_prompt_len, max_len, backend):
    """Choose a power-of-two prefill length up to max_len to keep JIT compilations minimal."""
    min_len = FLASH_CONTEXT_MULTIPLE if backend == FLASH_BACKEND else MIN_PREFILL_LEN
    bucket = max(min_len, PREFILL_MIN_BUCKET)
    while bucket < max_prompt_len:
        bucket *= BUCKET_GROWTH_FACTOR
    bucket = min(bucket, max_len)
    if backend == FLASH_BACKEND and bucket % FLASH_CONTEXT_MULTIPLE:
        if bucket + 1 <= max_len:
            bucket += 1
        else:
            raise ValueError(f"prefill length {bucket} must be even for backend {backend!r} within max_len {max_len}")
    return bucket


def _init_open_python(prompt, python_start_id, python_end_id, output_end_id):
    """Scan a prompt for any unmatched python_start token left open before generation."""
    open_tokens = None
    for tok in prompt:
        if tok == python_start_id:
            open_tokens = []
        elif tok in (python_end_id, output_end_id):
            open_tokens = None
        elif open_tokens is not None:
            open_tokens.append(tok)
    return open_tokens


class KVCacheEngine:
    """Batched KV-cached inference engine holding pre-stacked weights and compiled JAX kernels."""

    def __init__(self, params, config, dtype, backend, max_len, batch_size, tokenizer=None):
        """Validate model geometry, stack weights, precompute RoPE tables, and build JIT kernels."""
        missing = [name for name in MODEL_SETTINGS if name not in config]
        if missing:
            raise ValueError(f"config is missing required settings: {', '.join(missing)}")
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, got {max_len}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if backend not in ATTENTION_BACKENDS:
            raise ValueError(f"backend must be one of {ATTENTION_BACKENDS}, got {backend!r}")

        compute_dtype = jnp.dtype(dtype)
        if backend == FLASH_BACKEND:
            if compute_dtype != PRECISIONS[FLASH_PRECISION]:
                raise ValueError(f"backend {FLASH_BACKEND!r} requires dtype {FLASH_PRECISION}")
            if max_len % FLASH_CONTEXT_MULTIPLE:
                raise ValueError(f"backend {FLASH_BACKEND!r} requires even max_len, got {max_len}")
            if jax.devices()[0].platform != GPU_PLATFORM:
                raise ValueError(f"backend {FLASH_BACKEND!r} requires a GPU device")

        top_params, block_params = stack_params(params, dtype=compute_dtype)
        vocab_size, width = top_params["embedding"].shape
        num_heads = int(config["num_heads"])
        rotary_base = float(config["rotary_base"])
        attention_scale = float(config["attention_scale"])
        if int(config["vocab_size"]) != vocab_size:
            raise ValueError(f"config vocab_size {config['vocab_size']} does not match embedding rows {vocab_size}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if width % num_heads:
            raise ValueError(f"width {width} is not divisible by num_heads {num_heads}")
        head_width = width // num_heads
        if head_width % HEAD_WIDTH_MULTIPLE:
            raise ValueError(f"head_width {head_width} must be a multiple of {HEAD_WIDTH_MULTIPLE}")
        if head_width < HEAD_WIDTH_MULTIPLE * MIN_ROTATING_PAIRS:
            raise ValueError(f"head_width must be at least {HEAD_WIDTH_MULTIPLE * MIN_ROTATING_PAIRS}, got {head_width}")
        if rotary_base <= 1:
            raise ValueError(f"rotary_base must be above 1, got {rotary_base}")
        if attention_scale <= 0:
            raise ValueError(f"attention_scale must be positive, got {attention_scale}")

        self.config = dict(config)
        self.dtype = compute_dtype
        self.backend = backend
        self.max_len = int(max_len)
        self.batch_size = int(batch_size)
        self.vocab_size = int(vocab_size)
        self.width = int(width)
        self.num_heads = num_heads
        self.head_width = head_width
        self.num_layers = int(block_params["attention_gain"].shape[0])
        self.num_streams = (
            int(block_params[f"{MHC_ATTN_PREFIX}_b_pre"].shape[1])
            if f"{MHC_ATTN_PREFIX}_b_pre" in block_params
            else DEFAULT_STREAMS
        )
        self.engram_slots = int(top_params["engram_table"].shape[2]) if "engram_table" in top_params else DEFAULT_ENGRAM_SLOTS
        self.engram_canon = build_engram_canon_map(tokenizer) if (self.engram_slots > 0 and tokenizer is not None) else None
        self.rotary_base = rotary_base
        self.attention_scale = attention_scale
        self.tokenizer = tokenizer
        self.top_params = top_params
        self.block_params = block_params

        cos_all, sin_all = rotary_table(self.max_len, self.head_width, self.rotary_base)
        self.cos_all = cos_all.astype(self.dtype)
        self.sin_all = sin_all.astype(self.dtype)

        self.prefill_fn = make_prefill_fn(
            self.num_heads, self.head_width, self.max_len, self.dtype, self.backend, self.attention_scale, self.engram_canon
        )
        self.decode_fn = make_decode_fn(
            self.num_heads, self.head_width, self.max_len, self.dtype, self.attention_scale, self.engram_canon
        )
        self.decode_sample_fn = make_decode_sample_fn(
            self.num_heads, self.head_width, self.max_len, self.dtype, self.attention_scale, self.engram_canon
        )

    def update_params(self, params):
        """Replace engine weights in-place without recompiling the prefill or decode kernels."""
        top_params, block_params = stack_params(params, dtype=self.dtype)
        if top_params["embedding"].shape != (self.vocab_size, self.width):
            raise ValueError(
                f"updated embedding shape {top_params['embedding'].shape} does not match {(self.vocab_size, self.width)}"
            )
        if block_params["attention_gain"].shape[0] != self.num_layers:
            raise ValueError(
                f"updated num_layers {block_params['attention_gain'].shape[0]} does not match {self.num_layers}"
            )
        new_streams = (
            int(block_params[f"{MHC_ATTN_PREFIX}_b_pre"].shape[1])
            if f"{MHC_ATTN_PREFIX}_b_pre" in block_params
            else DEFAULT_STREAMS
        )
        if new_streams != self.num_streams:
            raise ValueError(f"updated residual_streams {new_streams} does not match {self.num_streams}")
        new_slots = int(top_params["engram_table"].shape[2]) if "engram_table" in top_params else DEFAULT_ENGRAM_SLOTS
        if new_slots != self.engram_slots:
            raise ValueError(f"updated engram_slots {new_slots} does not match {self.engram_slots}")
        self.top_params = top_params
        self.block_params = block_params

    def generate(
        self,
        prompts,
        max_new_tokens,
        temperature,
        top_k,
        stop_tokens,
        seed,
        python_tool_tokens=None,
        max_tool_calls=DEFAULT_MAX_TOOL_CALLS,
        tokenizer=None,
        tool_timeout_s=TOOL_TIMEOUT_S,
    ):
        """Generate completions for arbitrary prompts in fixed-size batches with optional Python tool use."""
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
        if temperature < GREEDY_TEMPERATURE:
            raise ValueError(f"temperature must be non-negative, got {temperature}")
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
            raise ValueError(f"top_k must be an integer, got {top_k!r}")
        top_k = int(top_k)
        if not 1 <= top_k <= self.vocab_size:
            raise ValueError(f"top_k must be in 1..{self.vocab_size}, got {top_k}")
        if max_tool_calls < 0:
            raise ValueError(f"max_tool_calls must be non-negative, got {max_tool_calls}")
        if tool_timeout_s <= 0:
            raise ValueError(f"tool_timeout_s must be positive, got {tool_timeout_s}")

        tok_obj = tokenizer if tokenizer is not None else self.tokenizer
        if python_tool_tokens is not None:
            if len(python_tool_tokens) != len(TOOL_TOKEN_NAMES):
                raise ValueError(f"python_tool_tokens must have {len(TOOL_TOKEN_NAMES)} ids")
            if tok_obj is None:
                raise ValueError("tokenizer must be provided when python_tool_tokens is enabled")
            python_start_id, python_end_id, output_start_id, output_end_id = (int(t) for t in python_tool_tokens)
        else:
            python_start_id = python_end_id = output_start_id = output_end_id = -1

        for idx, prompt in enumerate(prompts):
            if not prompt:
                raise ValueError(f"prompt {idx} is empty")
            if len(prompt) > self.max_len:
                raise ValueError(f"prompt {idx} length {len(prompt)} exceeds max_len {self.max_len}")

        if not prompts:
            return []

        stop_set = frozenset(int(t) for t in stop_tokens)
        temperature_arr = jnp.asarray(temperature, dtype=SCORE_PRECISION)
        rng_key = jax.random.PRNGKey(int(seed))
        results = []

        for start in range(0, len(prompts), self.batch_size):
            chunk = prompts[start : start + self.batch_size]
            active_count = len(chunk)
            max_prompt_len = max(len(prompt) for prompt in chunk)
            pad_len = _prefill_length(max_prompt_len, self.max_len, self.backend)

            prompt_ids_np = np.full((self.batch_size, pad_len), PAD_TOKEN_ID, dtype=INDEX_TYPE)
            prompt_lens_np = np.full((self.batch_size,), DUMMY_PROMPT_LEN, dtype=INDEX_TYPE)
            for idx, prompt in enumerate(chunk):
                prompt_ids_np[idx, : len(prompt)] = prompt
                prompt_lens_np[idx] = len(prompt)

            k_cache, v_cache, last_logits = self.prefill_fn(
                self.top_params,
                self.block_params,
                jnp.asarray(prompt_ids_np),
                jnp.asarray(prompt_lens_np),
                self.cos_all,
                self.sin_all,
            )

            generated_ids = [[] for _ in range(active_count)]
            generated_mask = [[] for _ in range(active_count)]
            tool_calls = [[] for _ in range(active_count)]
            finished = [False] * active_count
            pending_injection = [deque() for _ in range(active_count)]
            open_python = (
                [
                    _init_open_python(prompt, python_start_id, python_end_id, output_end_id)
                    for prompt in chunk
                ]
                if python_tool_tokens is not None
                else [None] * active_count
            )
            positions = [len(prompt) for prompt in chunk] + [DUMMY_POSITION] * (self.batch_size - active_count)
            done = [len(prompt) >= self.max_len for prompt in chunk] + [True] * (self.batch_size - active_count)

            step_tokens_np = np.full((self.batch_size,), PAD_TOKEN_ID, dtype=INDEX_TYPE)
            step_positions_np = np.full((self.batch_size,), DUMMY_POSITION, dtype=INDEX_TYPE)
            prev_tokens_np = np.zeros((self.batch_size, 2), dtype=INDEX_TYPE)
            for idx, prompt in enumerate(chunk):
                if len(prompt) >= 2:
                    prev_tokens_np[idx, 0] = prompt[-2]
                    prev_tokens_np[idx, 1] = prompt[-1]
                elif len(prompt) == 1:
                    prev_tokens_np[idx, 1] = prompt[-1]

            if not all(done):
                rng_key, step_key = jax.random.split(rng_key)
                next_tokens = sample_tokens(last_logits, step_key, temperature_arr, top_k)
                del last_logits
                for step in range(max_new_tokens):
                    sampled = np.asarray(next_tokens)
                    step_tokens_np.fill(PAD_TOKEN_ID)
                    step_positions_np.fill(DUMMY_POSITION)
                    step_prev_np = prev_tokens_np.copy()

                    for idx in range(active_count):
                        if done[idx]:
                            continue
                        write_pos = positions[idx]
                        if pending_injection[idx]:
                            tok = pending_injection[idx].popleft()
                            generated_ids[idx].append(tok)
                            generated_mask[idx].append(MASK_TOOL)
                            positions[idx] = write_pos + 1
                            step_tokens_np[idx] = tok
                            step_positions_np[idx] = write_pos
                            prev_tokens_np[idx, 0] = prev_tokens_np[idx, 1]
                            prev_tokens_np[idx, 1] = tok
                            if positions[idx] >= self.max_len:
                                done[idx] = True
                            continue

                        tok = int(sampled[idx])
                        generated_ids[idx].append(tok)
                        generated_mask[idx].append(MASK_MODEL)
                        positions[idx] = write_pos + 1
                        step_tokens_np[idx] = tok
                        step_positions_np[idx] = write_pos
                        prev_tokens_np[idx, 0] = prev_tokens_np[idx, 1]
                        prev_tokens_np[idx, 1] = tok

                        if tok in stop_set:
                            done[idx] = True
                            finished[idx] = True
                            continue

                        if python_tool_tokens is not None:
                            if tok == python_start_id:
                                open_python[idx] = []
                            elif tok == python_end_id:
                                if open_python[idx] is not None and len(tool_calls[idx]) < max_tool_calls:
                                    code_str = tok_obj.decode(open_python[idx])
                                    ok, output_str = run_python_tool(code_str, tool_timeout_s)
                                    tool_calls[idx].append((code_str, ok, output_str))
                                    injected = [output_start_id] + tok_obj.encode(output_str) + [output_end_id]
                                    pending_injection[idx].extend(injected)
                                open_python[idx] = None
                            elif tok == output_end_id:
                                open_python[idx] = None
                            elif open_python[idx] is not None:
                                open_python[idx].append(tok)

                        if positions[idx] >= self.max_len:
                            done[idx] = True

                    if all(done) or step + 1 == max_new_tokens:
                        break

                    rng_key, step_key = jax.random.split(rng_key)
                    prev_arg = jnp.asarray(step_prev_np) if self.engram_slots > 0 else None
                    k_cache, v_cache, next_tokens = self.decode_sample_fn(
                        self.top_params,
                        self.block_params,
                        k_cache,
                        v_cache,
                        jnp.asarray(step_tokens_np),
                        jnp.asarray(step_positions_np),
                        self.cos_all,
                        self.sin_all,
                        step_key,
                        temperature_arr,
                        top_k,
                        prev_arg,
                    )
            else:
                del last_logits

            del k_cache, v_cache

            for idx in range(active_count):
                results.append(
                    GenerationResult(
                        generated_ids=generated_ids[idx],
                        generated_mask=generated_mask[idx],
                        tool_calls=tool_calls[idx],
                        finished=finished[idx],
                    )
                )

        return results


def main():
    """Run batched KV-cached text generation from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help=f"directory with {WEIGHTS_FILE} and {CONFIG_FILE}")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", nargs="+", required=True, help="one or more texts to continue")
    parser.add_argument("--max-tokens", type=int, required=True, help="most tokens to add to each prompt")
    parser.add_argument("--batch-size", type=int, required=True, help="number of prompts to decode in parallel")
    parser.add_argument("--temperature", type=float, required=True, help="0 for greedy, positive for sampling")
    parser.add_argument("--top-k", type=int, required=True, help="pick among this many most likely tokens")
    parser.add_argument("--seed", type=int, required=True, help="seed for random sampling")
    parser.add_argument("--precision", choices=PRECISIONS, required=True)
    parser.add_argument("--attention", choices=ATTENTION_BACKENDS, required=True)
    parser.add_argument("--python-tool", choices=TOOL_MODES, required=True, help="enable or disable Python tool use")
    parser.add_argument("--max-tool-calls", type=int, required=True, help="most Python tool calls per prompt")
    args = parser.parse_args()

    for path in (args.tokenizer, args.model / WEIGHTS_FILE, args.model / CONFIG_FILE):
        if not path.is_file() or not path.stat().st_size:
            fail(f"{path} is missing or empty")
    if args.max_tokens <= 0:
        fail("--max-tokens must be positive")
    if args.batch_size <= 0:
        fail("--batch-size must be positive")
    if args.temperature < GREEDY_TEMPERATURE:
        fail("--temperature must be non-negative")
    if args.max_tool_calls < 0:
        fail("--max-tool-calls must be non-negative")
    if args.attention == FLASH_BACKEND:
        if args.precision != FLASH_PRECISION:
            fail(f"--attention {FLASH_BACKEND} needs --precision {FLASH_PRECISION}")
        if jax.devices()[0].platform != GPU_PLATFORM:
            fail(f"--attention {FLASH_BACKEND} needs a GPU")

    config = json.loads((args.model / CONFIG_FILE).read_text())
    missing = [name for name in CLI_SETTINGS if name not in config]
    if missing:
        fail(f"{args.model / CONFIG_FILE} lacks {', '.join(missing)}")
    if args.attention == FLASH_BACKEND and config["context_len"] % FLASH_CONTEXT_MULTIPLE:
        fail(f"--attention {FLASH_BACKEND} needs an even context_len")

    tokenizer = Tokenizer(args.tokenizer)
    if len(tokenizer.tokens) != config["vocab_size"]:
        fail(f"the tokenizer has {len(tokenizer.tokens)} tokens but the model was trained with {config['vocab_size']}")
    if not 1 <= args.top_k <= config["vocab_size"]:
        fail(f"--top-k must be between 1 and the vocabulary size ({config['vocab_size']})")
    if BOS not in tokenizer.special_tokens:
        fail(f"{args.tokenizer} has no {BOS} token")

    tool_tokens = None
    if args.python_tool == TOOL_ON:
        try:
            tool_tokens = python_tool_token_ids(tokenizer)
        except ValueError as exc:
            fail(str(exc))

    bos = tokenizer.special_tokens[BOS]
    prompts = [[bos] + tokenizer.encode(prompt) for prompt in args.prompt]
    for text, ids in zip(args.prompt, prompts):
        if len(ids) + args.max_tokens > config["context_len"]:
            fail(f"prompt {text!r} has {len(ids)} tokens; with --max-tokens it exceeds {config['context_len']}")

    params = load(args.model / WEIGHTS_FILE)
    engine = KVCacheEngine(
        params=params,
        config=config,
        dtype=PRECISIONS[args.precision],
        backend=args.attention,
        max_len=config["context_len"],
        batch_size=args.batch_size,
        tokenizer=tokenizer,
    )
    results = engine.generate(
        prompts=prompts,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        stop_tokens=(bos,),
        seed=args.seed,
        python_tool_tokens=tool_tokens,
        max_tool_calls=args.max_tool_calls,
    )
    for prompt_ids, res in zip(prompts, results):
        gen = res.generated_ids[:-1] if res.finished and res.generated_ids and res.generated_ids[-1] == bos else res.generated_ids
        print(tokenizer.decode(prompt_ids[1:] + gen))
        print(SEPARATOR)


if __name__ == "__main__":
    main()
