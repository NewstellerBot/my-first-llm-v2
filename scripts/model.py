"""A decoder-only transformer in JAX: token ids go in, a score for every possible next token comes out."""

import math
import unicodedata

import jax
import jax.numpy as jnp
import numpy as np

# The middle of each feed-forward layer is this many times wider than the model.
MLP_RATIO = 4
# Half of a head's dimension pairs turn with position and half ignore it, so a head's width must divide by this.
HEAD_WIDTH_MULTIPLE = 4
# At least this many pairs must turn with position so rotary_base sets a real range of wavelengths.
MIN_ROTATING_PAIRS = 2
# Scores are squashed smoothly into the range from minus this to plus this.
SCORE_CAP = 15
# Scores come out in full precision whatever the model computes in.
SCORE_PRECISION = jnp.float32
# Normalization, gain scaling, and linear accumulation run in full precision whatever the model computes in.
NORM_PRECISION = jnp.float32
# Keeps the norm from dividing by zero.
NORM_EPS = 1e-6
# Starting weights: embeddings have this standard deviation, matrices this variance divided by their number of inputs.
EMBEDDING_STD = 1.0
MATRIX_VARIANCE = 0.33
# Attention backends: cuDNN's flash attention (GPU, half precision only) or plain XLA (anywhere).
ATTENTION_BACKENDS = ("cudnn", "xla")
# Block activation memory modes: keep intermediates from forward, or recompute them block by block in backward.
KEEP = "keep"
RECOMPUTE = "recompute"
BLOCK_MEMORY = (KEEP, RECOMPUTE)
# Names of per-block, Engram, and MTP weights start with these prefixes when flattened.
BLOCK_PREFIX = "blocks."
ENGRAM_PREFIX = "engram_blocks."
MTP_PREFIX = "mtp_blocks."
# Manifold-Constrained Hyper-Connections (mHC, arXiv:2512.24880) settings and parameter tags.
DEFAULT_STREAMS = 1
MHC_TAG = "_mhc_"
MHC_ATTN_PREFIX = "attn_mhc"
MHC_MLP_PREFIX = "mlp_mhc"
MHC_ALPHA_COUNT = 3
MHC_ALPHA_INIT = 0.01
MHC_PHI_STD = 0.02
MHC_POST_SCALE = 2.0
MHC_RES_OFF_DIAG = -3.0
MHC_SINKHORN_ITERS = 12
MHC_BLOCK_KEYS = tuple(
    f"{prefix}_{suffix}"
    for prefix in (MHC_ATTN_PREFIX, MHC_MLP_PREFIX)
    for suffix in ("phi", "alpha", "b_pre", "b_post", "b_res")
)
# Engram conditional N-gram lookup memory settings (multi-head bigram + trigram hashing).
DEFAULT_ENGRAM_SLOTS = 0
ENGRAM_HEADS_PER_ORDER = 4
ENGRAM_NUM_HEADS = 2 * ENGRAM_HEADS_PER_ORDER
ENGRAM_TABLE_STD = 0.02
ENGRAM_TABLE_SUFFIX = "table"
ENGRAM_BLOCK_KEYS = ("table", "key", "value", "out")
ENGRAM_MIN_TWO_LAYER_DEPTH = 4
ENGRAM_SECOND_LAYER_DIV = 3
ENGRAM_HASH_M1 = (2654435761, 2246822519, 3266489917, 668265263)
ENGRAM_HASH_M2 = (374761393, 1597334677, 2082007225, 1103515245)
ENGRAM_HASH_M3 = (2869860233, 1664525, 214013, 134775813)
ENGRAM_AVALANCHE_MULT = 0x7FEB352D
ENGRAM_SHIFT_1 = 16
ENGRAM_SHIFT_2 = 15
# Multi-Token Prediction (DeepSeek-V3 sequential MTP) settings.
DEFAULT_MTP_TOKENS = 1
MTP_PROJECTION_INPUT_MULT = 2


def engram_layer_indices(num_layers):
    """Return the transformer block indices where Engram N-gram memory is injected."""
    if num_layers < ENGRAM_MIN_TWO_LAYER_DEPTH:
        return (0,)
    second = max(2, num_layers // ENGRAM_SECOND_LAYER_DIV)
    return (1, second)


def build_engram_canon_map(tokenizer):
    """Map raw vocabulary token ids to canonical NFKC-lowercased ids while preserving special tokens."""
    special_ids = set(tokenizer.special_tokens.values())
    canonical_to_id = {}
    mapping = np.zeros(len(tokenizer.tokens), dtype=np.int32)
    next_id = 1
    for tok_id, raw_bytes in enumerate(tokenizer.tokens):
        if tok_id in special_ids:
            continue
        text = unicodedata.normalize("NFKC", raw_bytes.decode("utf-8", errors="replace")).strip().lower()
        key = text if text else raw_bytes
        cid = canonical_to_id.get(key)
        if cid is None:
            cid = next_id
            canonical_to_id[key] = cid
            next_id += 1
        mapping[tok_id] = cid
    for tok_id in sorted(special_ids):
        mapping[tok_id] = next_id
        next_id += 1
    return jnp.asarray(mapping, dtype=jnp.int32)


def _engram_hash_mix(val, slots):
    """Apply a deterministic uint32 avalanche mix and map uniformly into 0..slots-1."""
    val = val ^ (val >> jnp.uint32(ENGRAM_SHIFT_1))
    val = val * jnp.uint32(ENGRAM_AVALANCHE_MULT)
    val = val ^ (val >> jnp.uint32(ENGRAM_SHIFT_2))
    return (val % jnp.uint32(slots)).astype(jnp.int32)


def engram_hashes_from_triples(c2, c1, c0, slots):
    """Compute 8 multi-head bigram (c1, c0) and trigram (c2, c1, c0) hash slot indices."""
    u2 = c2.astype(jnp.uint32)
    u1 = c1.astype(jnp.uint32)
    u0 = c0.astype(jnp.uint32)
    m1 = jnp.asarray(ENGRAM_HASH_M1, dtype=jnp.uint32)
    m2 = jnp.asarray(ENGRAM_HASH_M2, dtype=jnp.uint32)
    m3 = jnp.asarray(ENGRAM_HASH_M3, dtype=jnp.uint32)
    bi = _engram_hash_mix((u0[..., None] * m1) ^ (u1[..., None] * m2), slots)
    tri = _engram_hash_mix((u0[..., None] * m1) ^ (u1[..., None] * m2) ^ (u2[..., None] * m3), slots)
    return jnp.concatenate([bi, tri], axis=-1)


def engram_hashes(ids, slots, canon_map=None):
    """Compute causal bigram and trigram hash indices of shape (batch, length, 8) from token ids."""
    c0 = canon_map[ids] if canon_map is not None else ids.astype(jnp.int32)
    zero = jnp.zeros((c0.shape[0], 1), dtype=jnp.int32)
    c1 = jnp.concatenate([zero, c0[:, :-1]], axis=1)
    c2 = jnp.concatenate([zero, c1[:, :-1]], axis=1)
    return engram_hashes_from_triples(c2, c1, c0, slots)


def apply_engram(x, hash_ids, engram_block):
    """Retrieve hashed N-gram embeddings, gate them against residual context x, and add to x."""
    dtype = x.dtype
    width = x.shape[-1]
    head_idx = jnp.arange(ENGRAM_NUM_HEADS, dtype=jnp.int32)
    gathered = engram_block["table"][head_idx, hash_ids]
    emb = gathered.reshape(*hash_ids.shape[:-1], width).astype(dtype)
    k = jnp.matmul(emb, engram_block["key"].astype(dtype), preferred_element_type=NORM_PRECISION).astype(dtype)
    v = jnp.matmul(emb, engram_block["value"].astype(dtype), preferred_element_type=NORM_PRECISION).astype(dtype)
    scale = 1.0 / math.sqrt(width)
    if x.ndim == 4:
        dot = (
            jnp.einsum("btnw,btw->btn", norm(x), norm(k), preferred_element_type=NORM_PRECISION)[..., None] * scale
        )
        alpha = jax.nn.sigmoid(dot).astype(dtype)
        gated = alpha * jax.nn.silu(v)[:, :, None, :]
    else:
        dot = jnp.einsum("btw,btw->bt", norm(x), norm(k), preferred_element_type=NORM_PRECISION)[..., None] * scale
        alpha = jax.nn.sigmoid(dot).astype(dtype)
        gated = alpha * jax.nn.silu(v)
    delta = jnp.matmul(gated, engram_block["out"].astype(dtype), preferred_element_type=NORM_PRECISION).astype(dtype)
    return x + delta


def _mhc_weights(key, num_streams, width, prefix):
    """Initialize one sublayer's mHC weights so step 0 starts at standard identity residual flow."""
    flat_width = num_streams * width
    proj_out = 2 * num_streams + num_streams * num_streams
    phi = (MHC_PHI_STD / math.sqrt(flat_width)) * jax.random.normal(key, (flat_width, proj_out))
    b_res = jnp.full((num_streams, num_streams), MHC_RES_OFF_DIAG)
    b_res = b_res.at[jnp.arange(num_streams), jnp.arange(num_streams)].set(0.0).reshape(-1)
    return {
        f"{prefix}_phi": phi,
        f"{prefix}_alpha": jnp.full((MHC_ALPHA_COUNT,), MHC_ALPHA_INIT),
        f"{prefix}_b_pre": jnp.full((num_streams,), -math.log(num_streams - 1)),
        f"{prefix}_b_post": jnp.zeros(num_streams),
        f"{prefix}_b_res": b_res,
    }


def _engram_weights(key, slots, width):
    """Initialize one Engram conditional memory module with zero-initialized output projection."""
    table_key, key_k, val_k = jax.random.split(key, 3)
    head_dim = width // ENGRAM_NUM_HEADS
    return {
        "table": ENGRAM_TABLE_STD * jax.random.normal(table_key, (ENGRAM_NUM_HEADS, slots, head_dim)),
        "key": math.sqrt(MATRIX_VARIANCE / width) * jax.random.normal(key_k, (width, width)),
        "value": math.sqrt(MATRIX_VARIANCE / width) * jax.random.normal(val_k, (width, width)),
        "out": jnp.zeros((width, width)),
    }


def init(
    key,
    vocab_size,
    num_layers,
    width,
    num_streams=DEFAULT_STREAMS,
    engram_slots=DEFAULT_ENGRAM_SLOTS,
    mtp_tokens=DEFAULT_MTP_TOKENS,
):
    """Return starting weights with optional mHC streams, Engram N-gram tables, and sequential MTP heads."""
    for name, size in {
        "vocab_size": vocab_size,
        "num_layers": num_layers,
        "width": width,
        "num_streams": num_streams,
        "mtp_tokens": mtp_tokens,
    }.items():
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"{name} must be a positive integer, got {size!r}")
    if isinstance(engram_slots, bool) or not isinstance(engram_slots, int) or engram_slots < 0:
        raise ValueError(f"engram_slots must be a non-negative integer, got {engram_slots!r}")
    if engram_slots > 0 and width % ENGRAM_NUM_HEADS:
        raise ValueError(f"width {width} must be divisible by {ENGRAM_NUM_HEADS} when engram_slots > 0")

    engram_layers = engram_layer_indices(num_layers) if engram_slots > 0 else ()
    num_mtp = mtp_tokens - 1
    keys = jax.random.split(key, 1 + num_layers + len(engram_layers) + num_mtp)
    embedding_key = keys[0]
    block_keys = keys[1 : 1 + num_layers]
    engram_keys = keys[1 + num_layers : 1 + num_layers + len(engram_layers)]
    mtp_keys = keys[1 + num_layers + len(engram_layers) :]
    hidden = MLP_RATIO * width

    def matrix(subkey, inputs, outputs):
        return math.sqrt(MATRIX_VARIANCE / inputs) * jax.random.normal(subkey, (inputs, outputs))

    def base_block(subkey):
        query, key_, value, expand = jax.random.split(subkey, 4)
        return {
            "attention_gain": jnp.ones(width),
            "query": matrix(query, width, width),
            "query_bias": jnp.zeros(width),
            "key": matrix(key_, width, width),
            "key_bias": jnp.zeros(width),
            "value": matrix(value, width, width),
            "value_bias": jnp.zeros(width),
            "output": jnp.zeros((width, width)),
            "output_bias": jnp.zeros(width),
            "mlp_gain": jnp.ones(width),
            "expand": matrix(expand, width, hidden),
            "expand_bias": jnp.zeros(hidden),
            "shrink": jnp.zeros((hidden, width)),
            "shrink_bias": jnp.zeros(width),
        }

    def block(subkey):
        base_k, attn_mhc_key, mlp_mhc_key = jax.random.split(subkey, 3)
        weights = base_block(base_k)
        if num_streams > DEFAULT_STREAMS:
            weights |= _mhc_weights(attn_mhc_key, num_streams, width, MHC_ATTN_PREFIX)
            weights |= _mhc_weights(mlp_mhc_key, num_streams, width, MHC_MLP_PREFIX)
        return weights

    def mtp_block(subkey):
        base_k, proj_k = jax.random.split(subkey, 2)
        weights = base_block(base_k)
        weights |= {
            "mtp_h_gain": jnp.ones(width),
            "mtp_e_gain": jnp.ones(width),
            "mtp_proj": matrix(proj_k, MTP_PROJECTION_INPUT_MULT * width, width),
            "mtp_proj_bias": jnp.zeros(width),
        }
        return weights

    params = {
        "embedding": EMBEDDING_STD * jax.random.normal(embedding_key, (vocab_size, width)),
        "embedding_gain": jnp.ones(width),
        "blocks": [block(subkey) for subkey in block_keys],
        "head_gain": jnp.ones(width),
        "head": jnp.zeros((width, vocab_size)),
        "head_bias": jnp.zeros(vocab_size),
    }
    if engram_slots > 0:
        params["engram_blocks"] = [_engram_weights(subkey, engram_slots, width) for subkey in engram_keys]
    if num_mtp > 0:
        params["mtp_blocks"] = [mtp_block(subkey) for subkey in mtp_keys]
    return params


def norm(x):
    """Rescale each vector so that its root mean square is 1, accumulating in full precision."""
    y = x.astype(NORM_PRECISION)
    return (y * jax.lax.rsqrt(jnp.mean(jnp.square(y), axis=-1, keepdims=True) + NORM_EPS)).astype(x.dtype)


def linear(x, weight, bias):
    """Multiply by a weight matrix and add a bias, accumulating in full precision."""
    return (jnp.matmul(x, weight.astype(x.dtype), preferred_element_type=NORM_PRECISION) + bias.astype(NORM_PRECISION)).astype(x.dtype)


def rotary_table(length, head_width, rotary_base):
    """Return the cosine and sine of the angle for every position and every pair of dimensions."""
    rotating = head_width // HEAD_WIDTH_MULTIPLE
    # Wavelengths run from 2 pi up to 2 pi times rotary_base tokens; the second half of the pairs has speed zero.
    speeds = jnp.concatenate([rotary_base ** -jnp.linspace(0, 1, rotating), jnp.zeros(rotating)])
    angles = jnp.outer(jnp.arange(length), speeds)
    # The extra axis lines the table up with (batch, length, heads, head width).
    return jnp.cos(angles)[:, None, :], jnp.sin(angles)[:, None, :]


def rotate(x, cos, sin):
    """Turn each pair of dimensions by its position's angle, so attention sees how far apart tokens are."""
    cos, sin = cos.astype(x.dtype), sin.astype(x.dtype)
    a, b = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([a * cos + b * sin, b * cos - a * sin], axis=-1)


def attention(block, x, cos, sin, num_heads, backend, attention_scale):
    """Let every position gather information from itself and earlier positions."""
    batch, length, _ = x.shape

    def heads(name):
        """Project x and split the result into heads: (batch, length, heads, head width)."""
        return linear(x, block[name], block[f"{name}_bias"]).reshape(batch, length, num_heads, -1)

    # Normalizing queries and keys bounds how well they can match; attention_scale sets how sharp attention can get.
    query = rotate(norm(heads("query")), cos, sin)
    key = rotate(norm(heads("key")), cos, sin)
    value = heads("value")
    # Each position averages the values at and before it, weighted by how well its query matches their keys.
    mixed = jax.nn.dot_product_attention(query, key, value, scale=attention_scale, is_causal=True, implementation=backend)
    return linear(mixed.reshape(x.shape), block["output"], block["output_bias"])


def mlp(block, x):
    """Process each position on its own."""
    hidden = jnp.square(jax.nn.relu(linear(x, block["expand"], block["expand_bias"])))
    return linear(hidden, block["shrink"], block["shrink_bias"])


def residual_streams(params):
    """Return the number of parallel residual streams stored in params (1 for standard residual)."""
    blocks = params.get("blocks", ())
    if blocks and f"{MHC_ATTN_PREFIX}_b_pre" in blocks[0]:
        return int(blocks[0][f"{MHC_ATTN_PREFIX}_b_pre"].shape[0])
    return DEFAULT_STREAMS


def engram_slots_of(params):
    """Return the number of Engram hash slots per head stored in params (0 if disabled)."""
    engrams = params.get("engram_blocks", ())
    if engrams:
        return int(engrams[0]["table"].shape[1])
    return DEFAULT_ENGRAM_SLOTS


def mtp_tokens_of(params):
    """Return the total prediction horizon stored in params (1 for standard next-token prediction)."""
    return DEFAULT_MTP_TOKENS + len(params.get("mtp_blocks", ()))


@jax.checkpoint
def sinkhorn(logits):
    """Project logits onto doubly stochastic matrices on the Birkhoff polytope via unrolled log-space Sinkhorn-Knopp."""
    log_m = logits.astype(NORM_PRECISION)
    for _ in range(MHC_SINKHORN_ITERS):
        log_m = log_m - jax.nn.logsumexp(log_m, axis=-1, keepdims=True)
        log_m = log_m - jax.nn.logsumexp(log_m, axis=-2, keepdims=True)
    return jnp.exp(log_m)


def mhc_params(block, x, prefix):
    """Compute bounded H_pre, H_post, and doubly-stochastic H_res routing tensors in full precision."""
    num_streams, width = x.shape[-2], x.shape[-1]
    x_norm = norm(x.reshape(*x.shape[:-2], num_streams * width))
    raw = jnp.matmul(x_norm, block[f"{prefix}_phi"].astype(x.dtype), preferred_element_type=NORM_PRECISION)
    alpha = block[f"{prefix}_alpha"].astype(NORM_PRECISION)
    b_pre = block[f"{prefix}_b_pre"].astype(NORM_PRECISION)
    b_post = block[f"{prefix}_b_post"].astype(NORM_PRECISION)
    b_res = block[f"{prefix}_b_res"].astype(NORM_PRECISION).reshape(num_streams, num_streams)
    dyn_pre = raw[..., :num_streams]
    dyn_post = raw[..., num_streams : 2 * num_streams]
    dyn_res = raw[..., 2 * num_streams :].reshape(*x.shape[:-2], num_streams, num_streams)
    h_pre = jax.nn.sigmoid(alpha[0] * dyn_pre + b_pre)
    h_post = MHC_POST_SCALE * jax.nn.sigmoid(alpha[1] * dyn_post + b_post)
    h_res = sinkhorn(alpha[2] * dyn_res + b_res)
    return h_pre, h_post, h_res


def mhc_pre(x, h_pre):
    """Aggregate n parallel residual streams into one sublayer input vector without materializing extra axes."""
    return jnp.matmul(h_pre[..., None, :].astype(x.dtype), x, preferred_element_type=NORM_PRECISION)[..., 0, :].astype(x.dtype)


def mhc_combine(x, sub_out, h_res, h_post):
    """Mix residual streams via H_res matmul and write sublayer output back via H_post."""
    mixed = jnp.matmul(h_res.astype(x.dtype), x, preferred_element_type=NORM_PRECISION).astype(x.dtype)
    return mixed + h_post[..., None].astype(x.dtype) * sub_out[..., None, :]


def _forward_trunk(params, ids, num_heads, dtype, backend, rotary_base, attention_scale, recompute, engram_canon=None):
    """Run the transformer trunk and return (final_hidden, logits, cos, sin)."""
    width = params["embedding"].shape[1]
    if num_heads <= 0:
        raise ValueError(f"num_heads must be positive, got {num_heads}")
    if width % num_heads:
        raise ValueError(f"width {width} is not divisible by num_heads {num_heads}")
    head_width = width // num_heads
    if head_width % HEAD_WIDTH_MULTIPLE:
        raise ValueError(f"width per head must be a multiple of {HEAD_WIDTH_MULTIPLE} for rotary positions, got {head_width}")
    if head_width < HEAD_WIDTH_MULTIPLE * MIN_ROTATING_PAIRS:
        raise ValueError(f"width per head must be at least {HEAD_WIDTH_MULTIPLE * MIN_ROTATING_PAIRS} for rotary positions, got {head_width}")
    if backend not in ATTENTION_BACKENDS:
        raise ValueError(f"backend must be one of {ATTENTION_BACKENDS}, got {backend!r}")
    if rotary_base <= 1:
        raise ValueError(f"rotary_base must be above 1, got {rotary_base}")
    if attention_scale <= 0:
        raise ValueError(f"attention_scale must be positive, got {attention_scale}")
    cos, sin = rotary_table(ids.shape[1], head_width, rotary_base)
    cos, sin = cos.astype(dtype), sin.astype(dtype)

    def gained(x, gain):
        """Normalize x, then scale each dimension by a learned gain in full precision."""
        return (norm(x.astype(NORM_PRECISION)) * gain.astype(NORM_PRECISION)).astype(x.dtype)

    num_streams = residual_streams(params)
    slots = engram_slots_of(params)
    engram_blocks = params.get("engram_blocks", ())
    engram_by_layer = (
        dict(zip(engram_layer_indices(len(params["blocks"])), engram_blocks)) if slots > 0 else {}
    )
    hash_ids = engram_hashes(ids, slots, engram_canon) if slots > 0 else None

    def layer(x, block, cos, sin):
        """Each part of a block reads a normalized copy of the stream and adds its result back."""
        if num_streams == DEFAULT_STREAMS:
            x = x + attention(block, gained(x, block["attention_gain"]), cos, sin, num_heads, backend, attention_scale)
            return x + mlp(block, gained(x, block["mlp_gain"]))
        h_pre, h_post, h_res = mhc_params(block, x, MHC_ATTN_PREFIX)
        attn_out = attention(
            block, gained(mhc_pre(x, h_pre), block["attention_gain"]), cos, sin, num_heads, backend, attention_scale
        )
        x = mhc_combine(x, attn_out, h_res, h_post)
        h_pre, h_post, h_res = mhc_params(block, x, MHC_MLP_PREFIX)
        mlp_out = mlp(block, gained(mhc_pre(x, h_pre), block["mlp_gain"]))
        return mhc_combine(x, mlp_out, h_res, h_post)

    def layer_with_engram(x, block, engram_block, h_ids, cos, sin):
        """Inject Engram conditional memory before running one transformer block."""
        x = apply_engram(x, h_ids, engram_block)
        return layer(x, block, cos, sin)

    # Recomputing keeps only each block's input for the gradient: slightly slower, far less memory per token.
    apply_layer = jax.checkpoint(layer) if recompute else layer
    apply_engram_layer = jax.checkpoint(layer_with_engram) if recompute else layer_with_engram
    x = gained(params["embedding"][ids].astype(dtype), params["embedding_gain"])
    if num_streams > DEFAULT_STREAMS:
        x = jnp.broadcast_to(x[:, :, None, :], (x.shape[0], x.shape[1], num_streams, x.shape[2]))
    for idx, block in enumerate(params["blocks"]):
        if idx in engram_by_layer:
            x = apply_engram_layer(x, block, engram_by_layer[idx], hash_ids, cos, sin)
        else:
            x = apply_layer(x, block, cos, sin)
    if num_streams > DEFAULT_STREAMS:
        x = jnp.mean(x.astype(NORM_PRECISION), axis=-2).astype(dtype)
    scores = jnp.matmul(gained(x, params["head_gain"]), params["head"].astype(dtype), preferred_element_type=SCORE_PRECISION) + params["head_bias"].astype(SCORE_PRECISION)
    # Capping the scores keeps any single prediction from becoming arbitrarily confident.
    scores = SCORE_CAP * scores * jax.lax.rsqrt(jnp.square(scores) + SCORE_CAP**2)
    return x, scores, cos, sin


def _forward(params, ids, num_heads, dtype, backend, rotary_base, attention_scale, recompute, engram_canon=None):
    """Map token ids of shape (batch, length) to scores of shape (batch, length, vocab_size)."""
    _, scores, _, _ = _forward_trunk(
        params, ids, num_heads, dtype, backend, rotary_base, attention_scale, recompute, engram_canon
    )
    return scores


def forward_with_mtp(params, window_ids, num_heads, dtype, backend, rotary_base, attention_scale, recompute=False, engram_canon=None):
    """Return a list of K logit tensors (B, T, V) for main next-token prediction and K-1 sequential MTP depths."""
    num_tokens = mtp_tokens_of(params)
    length = window_ids.shape[1] - (num_tokens - 1)
    if length <= 0:
        raise ValueError(f"window_ids length {window_ids.shape[1]} is too short for {num_tokens} MTP tokens")

    h, main_scores, cos, sin = _forward_trunk(
        params, window_ids[:, :length], num_heads, dtype, backend, rotary_base, attention_scale, recompute, engram_canon
    )
    all_scores = [main_scores]
    if num_tokens == DEFAULT_MTP_TOKENS:
        return all_scores

    def gained(x, gain):
        """Normalize x, then scale each dimension by a learned gain in full precision."""
        return (norm(x.astype(NORM_PRECISION)) * gain.astype(NORM_PRECISION)).astype(x.dtype)

    def mtp_step(prev_h, next_ids, mtp_block, cos, sin):
        """Fuse previous depth's hidden state with shifted next-token embedding through one MTP block."""
        next_emb = gained(params["embedding"][next_ids].astype(dtype), params["embedding_gain"])
        fused = jnp.concatenate([gained(prev_h, mtp_block["mtp_h_gain"]), gained(next_emb, mtp_block["mtp_e_gain"])], axis=-1)
        x = linear(fused, mtp_block["mtp_proj"], mtp_block["mtp_proj_bias"])
        x = x + attention(mtp_block, gained(x, mtp_block["attention_gain"]), cos, sin, num_heads, backend, attention_scale)
        return x + mlp(mtp_block, gained(x, mtp_block["mlp_gain"]))

    apply_mtp = jax.checkpoint(mtp_step) if recompute else mtp_step
    for depth, mtp_block in enumerate(params["mtp_blocks"], start=1):
        h = apply_mtp(h, window_ids[:, depth : depth + length], mtp_block, cos, sin)
        scores = jnp.matmul(gained(h, params["head_gain"]), params["head"].astype(dtype), preferred_element_type=SCORE_PRECISION) + params["head_bias"].astype(SCORE_PRECISION)
        all_scores.append(SCORE_CAP * scores * jax.lax.rsqrt(jnp.square(scores) + SCORE_CAP**2))
    return all_scores


def forward(params, ids, num_heads, dtype, backend, rotary_base, attention_scale, engram_canon=None):
    """Map token ids of shape (batch, length) to scores, keeping block intermediates for gradients."""
    return _forward(params, ids, num_heads, dtype, backend, rotary_base, attention_scale, False, engram_canon)


def forward_recompute(params, ids, num_heads, dtype, backend, rotary_base, attention_scale, engram_canon=None):
    """Map token ids of shape (batch, length) to scores, recomputing each block in the backward pass."""
    return _forward(params, ids, num_heads, dtype, backend, rotary_base, attention_scale, True, engram_canon)


def flatten(params):
    """Name every array by its place in the model, such as blocks.3.query."""
    skip = ("blocks", "engram_blocks", "mtp_blocks")
    arrays = {name: value for name, value in params.items() if name not in skip}
    for index, block in enumerate(params["blocks"]):
        for name, value in block.items():
            arrays[f"{BLOCK_PREFIX}{index}.{name}"] = value
    for index, block in enumerate(params.get("engram_blocks", ())):
        for name, value in block.items():
            arrays[f"{ENGRAM_PREFIX}{index}.{name}"] = value
    for index, block in enumerate(params.get("mtp_blocks", ())):
        for name, value in block.items():
            arrays[f"{MTP_PREFIX}{index}.{name}"] = value
    return arrays


def unflatten(arrays):
    """Rebuild the nested weights from the names flatten gives."""
    params, blocks, engram_blocks, mtp_blocks = {}, {}, {}, {}
    for name, value in arrays.items():
        if name.startswith(BLOCK_PREFIX):
            index, part = name.removeprefix(BLOCK_PREFIX).split(".")
            blocks.setdefault(int(index), {})[part] = value
        elif name.startswith(ENGRAM_PREFIX):
            index, part = name.removeprefix(ENGRAM_PREFIX).split(".")
            engram_blocks.setdefault(int(index), {})[part] = value
        elif name.startswith(MTP_PREFIX):
            index, part = name.removeprefix(MTP_PREFIX).split(".")
            mtp_blocks.setdefault(int(index), {})[part] = value
        else:
            params[name] = value
    params["blocks"] = [blocks[index] for index in sorted(blocks)]
    if engram_blocks:
        params["engram_blocks"] = [engram_blocks[index] for index in sorted(engram_blocks)]
    if mtp_blocks:
        params["mtp_blocks"] = [mtp_blocks[index] for index in sorted(mtp_blocks)]
    return params


def save(path, params):
    """Write the weights to one file."""
    np.savez(path, **flatten(params))


def load(path):
    """Read weights written by save."""
    with np.load(path) as arrays:
        return unflatten({name: jnp.asarray(arrays[name]) for name in arrays.files})
