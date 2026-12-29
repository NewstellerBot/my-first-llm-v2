"""Fine-tune a pretrained model on masked next-token targets where only assistant tokens contribute to the loss."""

import argparse
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from bpe import Tokenizer
from model import (
    ATTENTION_BACKENDS,
    BLOCK_MEMORY,
    BLOCK_PREFIX,
    DEFAULT_ENGRAM_SLOTS,
    DEFAULT_MTP_TOKENS,
    DEFAULT_STREAMS,
    ENGRAM_PREFIX,
    ENGRAM_TABLE_SUFFIX,
    KEEP,
    MHC_TAG,
    MTP_PREFIX,
    RECOMPUTE,
    build_engram_canon_map,
    flatten,
    forward,
    forward_recompute,
    init,
    save,
    unflatten,
)
from optim import adam, muon
from train import (
    BLANK,
    CONFIG_FILE,
    CONFIG_INDENT,
    EMBEDDING,
    FLASH_BACKEND,
    FLASH_CONTEXT_MULTIPLE,
    FLASH_PRECISION,
    GPU_PLATFORM,
    GRAD_CLIP_EPS,
    HEAD,
    HEAD_BIAS,
    INDEX_TYPE,
    LOG_FILE,
    LOG_FORMATS,
    MATRIX_DIMS,
    MAX_TOKEN_ID,
    NO_WEIGHT_DECAY,
    PRECISIONS,
    SCALAR_TYPE,
    SHAPE_SETTINGS,
    STEP_TYPE,
    TOKEN_CHECK_CHUNK,
    TOKEN_TYPE,
    VECTOR_DIMS,
    WEIGHTS_FILE,
    fail,
    lr_scale,
)

# Mask flags are stored on disk as unsigned bytes in {0, 1} and cast to float32 for loss weighting.
MASK_TYPE = np.uint8
MASK_COMPUTE_TYPE = np.float32
MAX_MASK_VALUE = 1
# Floor on masked target counts so an all-zero-mask batch produces zero loss instead of NaN.
MIN_MASK_TOKENS = 1.0
# Files read from the SFT data directory.
TRAIN_TOKENS_FILE = "train_tokens.bin"
TRAIN_MASK_FILE = "train_mask.bin"
VAL_TOKENS_FILE = "val_tokens.bin"
VAL_MASK_FILE = "val_mask.bin"
# Maps --block-memory choices to the corresponding forward implementation.
FORWARD_FNS = {KEEP: forward, RECOMPUTE: forward_recompute}
# Constants for shape tracing, initial accumulators, clipping ceiling, and compilation probe.
SHAPE_SEED = 0
FIRST_STEP = 1
ZERO = 0.0
MAX_CLIP_SCALE = 1.0
# Minimum rotary base allowed by the model.
MIN_ROTARY_BASE = 1.0
# Errors caught when reading starting model files or the tokenizer.
LOAD_ERRORS = (OSError, EOFError, KeyError, TypeError, ValueError, zipfile.BadZipFile)


def batch(tokens, mask, start, batch_size, context_len):
    """Cut rows of context_len tokens and shifted target masks from the stream."""
    length = batch_size * context_len
    token_chunk = np.asarray(tokens[start : start + length + 1], dtype=INDEX_TYPE)
    mask_chunk = np.asarray(mask[start + 1 : start + length + 1], dtype=MASK_COMPUTE_TYPE)
    shape = (batch_size, context_len)
    return jnp.asarray(token_chunk[:-1].reshape(shape)), jnp.asarray(token_chunk[1:].reshape(shape)), jnp.asarray(mask_chunk.reshape(shape))


def step_batch(tokens, mask, start, accumulate, batch_size, context_len):
    """Cut one update's microbatches of tokens and shifted target masks from the stream."""
    length = accumulate * batch_size * context_len
    token_chunk = np.asarray(tokens[start : start + length + 1], dtype=INDEX_TYPE)
    mask_chunk = np.asarray(mask[start + 1 : start + length + 1], dtype=MASK_COMPUTE_TYPE)
    shape = (accumulate, batch_size, context_len)
    return jnp.asarray(token_chunk[:-1].reshape(shape)), jnp.asarray(token_chunk[1:].reshape(shape)), jnp.asarray(mask_chunk.reshape(shape))


def epoch_order(seed, epoch, num_blocks):
    """Return a deterministic shuffled block permutation for one epoch."""
    order = np.arange(num_blocks)
    np.random.default_rng(seed + epoch).shuffle(order)
    return order


def check_split(tokens_path, mask_path, tokens, mask, needed, vocab_size):
    """Verify a split's lengths, token ids, and binary mask flags in bounded chunks."""
    if len(tokens) != len(mask):
        fail(f"{tokens_path} has {len(tokens)} tokens but {mask_path} has {len(mask)} mask flags")
    if needed > len(tokens):
        fail(f"this run needs {needed} tokens but {tokens_path} has {len(tokens)}")
    check_vocab = vocab_size <= MAX_TOKEN_ID
    for offset in range(0, needed, TOKEN_CHECK_CHUNK):
        end = min(offset + TOKEN_CHECK_CHUNK, needed)
        if check_vocab and int(tokens[offset:end].max()) >= vocab_size:
            fail(f"{tokens_path} has token ids outside the tokenizer's vocabulary of {vocab_size}")
        if int(mask[offset:end].max()) > MAX_MASK_VALUE:
            fail(f"{mask_path} has mask values outside {{0, {MAX_MASK_VALUE}}}")


def load_start_weights(path, expected):
    """Read starting weights and verify their names, shapes, dtypes, and finiteness."""
    try:
        with np.load(path) as saved:
            missing = sorted(set(expected) - set(saved.files))
            extra = sorted(set(saved.files) - set(expected))
            if missing or extra:
                fail(f"{path} weight keys do not match config (missing: {missing}, extra: {extra})")
            weights = {}
            for name, spec in expected.items():
                raw = saved[name]
                if raw.shape != spec.shape or raw.dtype != spec.dtype:
                    fail(f"{path} weight {name} has shape {raw.shape} and dtype {raw.dtype}, expected {spec.shape} and {spec.dtype}")
                if not np.all(np.isfinite(raw)):
                    fail(f"{path} weight {name} contains non-finite values")
                weights[name] = jnp.asarray(raw)
    except LOAD_ERRORS as error:
        fail(f"{path} is not a readable weights file: {error}")
    return weights


def masked_loss_and_count(weights, x, y, m, num_heads, dtype, attention, rotary_base, attention_scale, forward_fn, engram_canon=None):
    """Sum masked next-token cross-entropy and active target count for one batch."""
    scores = forward_fn(unflatten(weights), x, num_heads, dtype, attention, rotary_base, attention_scale, engram_canon)
    target = jnp.take_along_axis(scores, y[..., None], axis=-1)[..., 0]
    ce = jax.nn.logsumexp(scores, axis=-1) - target
    return jnp.sum(ce * m), jnp.sum(m)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help=f"directory with {TRAIN_TOKENS_FILE}, {TRAIN_MASK_FILE}, {VAL_TOKENS_FILE}, and {VAL_MASK_FILE}")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help=f"directory for {WEIGHTS_FILE}, {CONFIG_FILE} and {LOG_FILE}")
    parser.add_argument("--start", type=Path, required=True, help=f"directory of a pretrained or repaired model with {WEIGHTS_FILE} and {CONFIG_FILE}")
    parser.add_argument("--context-len", type=int, required=True, help="tokens per row")
    parser.add_argument("--rotary-base", type=float, required=True, help="rotary wavelengths run from 2 pi to 2 pi times this many tokens")
    parser.add_argument("--attention-scale", type=float, required=True, help="multiplies the match of normalized queries and keys; higher is sharper")
    parser.add_argument("--batch-size", type=int, required=True, help="rows per forward pass")
    parser.add_argument("--accumulate", type=int, required=True, help="forward passes per weight update")
    parser.add_argument("--steps", type=int, required=True, help="weight updates")
    parser.add_argument("--precision", choices=PRECISIONS, required=True)
    parser.add_argument("--attention", choices=ATTENTION_BACKENDS, required=True)
    parser.add_argument("--block-memory", choices=BLOCK_MEMORY, required=True, help="keep block activations or recompute them in backward")
    parser.add_argument("--matrix-lr", type=float, required=True, help="Muon learning rate for the matrices in the blocks")
    parser.add_argument("--embedding-lr", type=float, required=True, help="Adam learning rate for the input table")
    parser.add_argument("--head-lr", type=float, required=True, help="Adam learning rate for the output table and its bias")
    parser.add_argument("--vector-lr", type=float, required=True, help="Adam learning rate for gains and biases")
    parser.add_argument("--muon-weight-decay", type=float, required=True, help="shrinks the weights Muon updates each step")
    parser.add_argument("--adam-weight-decay", type=float, required=True, help="shrinks the token tables Adam updates each step")
    parser.add_argument("--grad-clip", type=float, required=True, help="global gradient L2 norm ceiling before an optimizer update")
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--cooldown-steps", type=int, required=True)
    parser.add_argument("--log-every", type=int, required=True, help=f"steps between rows of {LOG_FILE}")
    parser.add_argument("--eval-every", type=int, required=True, help="steps between validation checks")
    parser.add_argument("--val-tokens", type=int, required=True, help="validation tokens per check")
    parser.add_argument("--seed", type=int, required=True, help="seed for per-epoch block shuffling")
    args = parser.parse_args()

    positive = ("context_len", "attention_scale", "batch_size", "accumulate", "steps", "matrix_lr")
    positive += ("embedding_lr", "head_lr", "vector_lr", "grad_clip", "log_every", "eval_every", "val_tokens")
    for name in positive:
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            fail(f"--{name.replace('_', '-')} must be positive")
    for name in ("muon_weight_decay", "adam_weight_decay", "warmup_steps", "cooldown_steps", "seed"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            fail(f"--{name.replace('_', '-')} must not be negative")
    if not math.isfinite(args.rotary_base) or args.rotary_base <= MIN_ROTARY_BASE:
        fail(f"--rotary-base must be above {MIN_ROTARY_BASE:g}")
    if args.eval_every % args.log_every:
        fail("--eval-every must be a multiple of --log-every")
    if args.warmup_steps + args.cooldown_steps > args.steps:
        fail("--warmup-steps plus --cooldown-steps must not exceed --steps")
    if args.attention == FLASH_BACKEND:
        if args.precision != FLASH_PRECISION:
            fail(f"--attention {FLASH_BACKEND} needs --precision {FLASH_PRECISION}")
        if args.context_len % FLASH_CONTEXT_MULTIPLE:
            fail(f"--attention {FLASH_BACKEND} needs a --context-len divisible by {FLASH_CONTEXT_MULTIPLE}")
        if jax.devices()[0].platform != GPU_PLATFORM:
            fail(f"--attention {FLASH_BACKEND} needs a GPU")
    if args.output.exists() and not args.output.is_dir():
        fail(f"{args.output} exists and is not a directory")
    if args.start.resolve() == args.output.resolve():
        fail("--output must not resolve to the same path as --start")

    batch_tokens = args.batch_size * args.context_len
    step_tokens = args.accumulate * batch_tokens
    total_tokens = args.steps * step_tokens
    if args.val_tokens % batch_tokens:
        fail(f"--val-tokens must be a multiple of batch size times context length ({batch_tokens})")

    train_tokens_path = args.data / TRAIN_TOKENS_FILE
    train_mask_path = args.data / TRAIN_MASK_FILE
    val_tokens_path = args.data / VAL_TOKENS_FILE
    val_mask_path = args.data / VAL_MASK_FILE
    start_config_path = args.start / CONFIG_FILE
    start_weights_path = args.start / WEIGHTS_FILE
    required_files = (
        args.tokenizer,
        start_config_path,
        start_weights_path,
        train_tokens_path,
        train_mask_path,
        val_tokens_path,
        val_mask_path,
    )
    for path in required_files:
        if not path.is_file() or not path.stat().st_size:
            fail(f"{path} is missing or empty")

    token_bytes = np.dtype(TOKEN_TYPE).itemsize
    for path in (train_tokens_path, val_tokens_path):
        if path.stat().st_size % token_bytes:
            fail(f"{path} byte size is not a multiple of {token_bytes}")

    try:
        tokenizer = Tokenizer(args.tokenizer)
        vocab_size = len(tokenizer.tokens)
    except LOAD_ERRORS as error:
        fail(f"{args.tokenizer} is not a readable tokenizer: {error}")

    try:
        started_config = json.loads(start_config_path.read_text())
    except LOAD_ERRORS as error:
        fail(f"{start_config_path} is not readable: {error}")
    if not isinstance(started_config, dict):
        fail(f"{start_config_path} must contain a JSON object")
    for name in SHAPE_SETTINGS:
        value = started_config.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            fail(f"{start_config_path} must have a positive integer for {name!r}")
    if started_config["vocab_size"] != vocab_size:
        fail(f"the tokenizer has {vocab_size} tokens but {start_config_path} has {started_config['vocab_size']}")
    num_layers = started_config["num_layers"]
    num_heads = started_config["num_heads"]
    width = started_config["width"]
    num_streams = started_config.get("residual_streams", DEFAULT_STREAMS)
    engram_slots = started_config.get("engram_slots", DEFAULT_ENGRAM_SLOTS)
    mtp_tokens = started_config.get("mtp_tokens", DEFAULT_MTP_TOKENS)
    engram_canon = build_engram_canon_map(tokenizer) if engram_slots > 0 else None

    try:
        # Infer expected weight shapes and dtypes without allocating a random copy of the model.
        expected_weights = jax.eval_shape(
            lambda: flatten(
                init(jax.random.key(SHAPE_SEED), vocab_size, num_layers, width, num_streams, engram_slots, mtp_tokens)
            )
        )
    except ValueError as error:
        fail(f"the model rejected these settings: {error}")

    train_tokens = np.memmap(train_tokens_path, dtype=TOKEN_TYPE, mode="r")
    train_mask = np.memmap(train_mask_path, dtype=MASK_TYPE, mode="r")
    val_tokens = np.memmap(val_tokens_path, dtype=TOKEN_TYPE, mode="r")
    val_mask = np.memmap(val_mask_path, dtype=MASK_TYPE, mode="r")

    num_blocks = (len(train_tokens) - 1) // step_tokens
    if num_blocks < 1:
        fail(f"one step needs {step_tokens + 1} tokens but {train_tokens_path} has {len(train_tokens)}")
    check_split(train_tokens_path, train_mask_path, train_tokens, train_mask, len(train_tokens), vocab_size)
    check_split(val_tokens_path, val_mask_path, val_tokens, val_mask, args.val_tokens + 1, vocab_size)

    weights = load_start_weights(start_weights_path, expected_weights)
    num_params = sum(weight.size for weight in weights.values())
    config = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    config |= {
        "num_layers": num_layers,
        "num_heads": num_heads,
        "width": width,
        "residual_streams": num_streams,
        "engram_slots": engram_slots,
        "mtp_tokens": mtp_tokens,
        "vocab_size": vocab_size,
        "num_params": num_params,
    }

    dtype = PRECISIONS[args.precision]
    forward_fn = FORWARD_FNS[args.block_memory]
    table_rates = {EMBEDDING: args.embedding_lr, HEAD: args.head_lr, HEAD_BIAS: args.head_lr}
    muon_prefixes = (BLOCK_PREFIX, ENGRAM_PREFIX, MTP_PREFIX)

    def uses_muon(name, weight):
        """Muon takes 2D block, Engram projection, and MTP matrices; Adam takes tables, routers, gains and biases."""
        return name.startswith(muon_prefixes) and MHC_TAG not in name and weight.ndim == MATRIX_DIMS

    def adam_rate(name, weight):
        """Vocabulary tables use embedding/head rates; Engram tables, mHC routers, gains and biases share vector_lr."""
        if name in table_rates:
            return table_rates[name]
        if name.startswith(ENGRAM_PREFIX) and name.endswith(ENGRAM_TABLE_SUFFIX):
            return args.vector_lr
        if MHC_TAG in name or weight.ndim == VECTOR_DIMS:
            return args.vector_lr
        raise ValueError(f"no learning rate is set for {name}")

    def adam_decay(name, weight):
        """Dense 2D token tables get Adam weight decay; sparse Engram tables, mHC routers, gains and biases do not."""
        if name.startswith(ENGRAM_PREFIX) and name.endswith(ENGRAM_TABLE_SUFFIX):
            return NO_WEIGHT_DECAY
        if MHC_TAG in name or weight.ndim == VECTOR_DIMS:
            return NO_WEIGHT_DECAY
        if weight.ndim == MATRIX_DIMS:
            return args.adam_weight_decay
        raise ValueError(f"no weight decay is set for {name}")

    adam_rates = {name: adam_rate(name, weight) for name, weight in weights.items() if not uses_muon(name, weight)}
    adam_decays = {name: adam_decay(name, weight) for name, weight in weights.items() if not uses_muon(name, weight)}
    # Muon keeps one running average per weight; Adam keeps two.
    state = {
        name: jnp.zeros_like(weight) if uses_muon(name, weight) else (jnp.zeros_like(weight), jnp.zeros_like(weight))
        for name, weight in weights.items()
    }

    def train_loss_fn(weights, x, y, m):
        """Compute masked cross-entropy sum and active target count with the chosen block memory mode."""
        return masked_loss_and_count(
            weights, x, y, m, num_heads, dtype, args.attention, args.rotary_base, args.attention_scale, forward_fn, engram_canon
        )

    def eval_loss_fn(weights, x, y, m):
        """Compute masked cross-entropy sum and active target count for validation."""
        return masked_loss_and_count(
            weights, x, y, m, num_heads, dtype, args.attention, args.rotary_base, args.attention_scale, forward, engram_canon
        )

    grad_fn = jax.value_and_grad(train_loss_fn, has_aux=True)

    @jax.jit(donate_argnums=(0, 1))
    def train_step(weights, state, xs, ys, ms, step, scale):
        """Accumulate exact token-weighted masked gradients, clip their norm, and apply one optimizer update."""
        def accumulate_step(carry, triple):
            grads, loss_sum, mask_sum = carry
            x, y, m = triple
            (batch_loss, batch_mask), batch_grads = grad_fn(weights, x, y, m)
            return (jax.tree.map(jnp.add, grads, batch_grads), loss_sum + batch_loss, mask_sum + batch_mask), None

        zero_grads = jax.tree.map(jnp.zeros_like, weights)
        (grad_sum, loss_sum, mask_sum), _ = jax.lax.scan(
            accumulate_step,
            (zero_grads, SCALAR_TYPE(ZERO), SCALAR_TYPE(ZERO)),
            (xs, ys, ms),
        )
        denom = jnp.maximum(mask_sum, SCALAR_TYPE(MIN_MASK_TOKENS))
        grads = jax.tree.map(lambda grad: grad / denom, grad_sum)
        loss = loss_sum / denom
        grad_norm = jnp.sqrt(sum(jnp.sum(jnp.square(grad)) for grad in grads.values()))
        clip = jnp.minimum(MAX_CLIP_SCALE, args.grad_clip / (grad_norm + GRAD_CLIP_EPS))
        new_weights, new_state = {}, {}
        for name, weight in weights.items():
            grad = grads[name] * clip
            if uses_muon(name, weight):
                new_weights[name], new_state[name] = muon(weight, grad, state[name], scale * args.matrix_lr, args.muon_weight_decay, dtype)
            else:
                mean, variance = state[name]
                stepped, mean, variance = adam(weight, grad, mean, variance, step, scale * adam_rates[name], adam_decays[name])
                new_weights[name], new_state[name] = stepped, (mean, variance)
        return new_weights, new_state, loss, grad_norm

    evaluate_batch = jax.jit(eval_loss_fn)
    sample_xs, sample_ys, sample_ms = step_batch(train_tokens, train_mask, 0, args.accumulate, args.batch_size, args.context_len)
    try:
        # Compiling before the timer starts catches model errors without donating weights and keeps compile time out of the log.
        compiled_step = train_step.lower(weights, state, sample_xs, sample_ys, sample_ms, STEP_TYPE(FIRST_STEP), SCALAR_TYPE(MAX_CLIP_SCALE)).compile()
    except (ValueError, NotImplementedError) as error:
        fail(f"the model rejected these settings: {error}")

    epochs = args.steps / num_blocks
    print(f"{num_params} parameters, {step_tokens} tokens per step, {total_tokens} tokens in total ({epochs:.2f} epochs over {num_blocks} blocks)", file=sys.stderr)
    args.output.mkdir(parents=True, exist_ok=True)
    # The settings are written before training so a run can be followed, and traced back, while it is going.
    (args.output / CONFIG_FILE).write_text(json.dumps(config, indent=CONFIG_INDENT) + "\n")
    with open(args.output / LOG_FILE, "w") as log:
        print(",".join(LOG_FORMATS), file=log, flush=True)
        seconds, losses, grad_norms = ZERO, [], []
        cached_epoch, order = None, None
        started = time.perf_counter()
        for step in range(FIRST_STEP, args.steps + 1):
            epoch, block_offset = divmod(step - 1, num_blocks)
            if epoch != cached_epoch:
                order = epoch_order(args.seed, epoch, num_blocks)
                cached_epoch = epoch
            start = int(order[block_offset]) * step_tokens
            xs, ys, ms = step_batch(train_tokens, train_mask, start, args.accumulate, args.batch_size, args.context_len)
            scale = lr_scale(step, args.steps, args.warmup_steps, args.cooldown_steps)
            weights, state, loss, grad_norm = compiled_step(weights, state, xs, ys, ms, STEP_TYPE(step), SCALAR_TYPE(scale))
            losses.append(loss)
            grad_norms.append(grad_norm)
            last = step == args.steps
            if step % args.log_every == 0 or last:
                # Reading the queued scalars waits for the device, stopping the clock at the end of the window.
                step_losses = [float(value) for value in losses]
                step_grad_norms = [float(value) for value in grad_norms]
                lap = time.perf_counter() - started
                for offset, value in enumerate(step_losses):
                    if not math.isfinite(value):
                        fail(f"the loss became {value} at step {step - len(step_losses) + 1 + offset}")
                for offset, value in enumerate(step_grad_norms):
                    if not math.isfinite(value):
                        fail(f"the gradient norm became {value} at step {step - len(step_grad_norms) + 1 + offset}")
                seconds += lap
                val_loss = None
                if step % args.eval_every == 0 or last:
                    val_pairs = [
                        evaluate_batch(weights, *batch(val_tokens, val_mask, val_start, args.batch_size, args.context_len))
                        for val_start in range(0, args.val_tokens, batch_tokens)
                    ]
                    val_loss_sum = sum(float(batch_loss) for batch_loss, _ in val_pairs)
                    val_mask_sum = sum(float(batch_mask) for _, batch_mask in val_pairs)
                    val_loss = val_loss_sum / max(val_mask_sum, MIN_MASK_TOKENS)
                    if not math.isfinite(val_loss):
                        fail(f"the validation loss became {val_loss} at step {step}")
                tokens_seen = step * step_tokens
                row = (step, tokens_seen, seconds, sum(step_losses) / len(step_losses), val_loss, max(step_grad_norms), scale, len(step_losses) * step_tokens / lap)
                cells = [BLANK if value is None else form.format(value) for form, value in zip(LOG_FORMATS.values(), row)]
                print(",".join(cells), file=log, flush=True)
                if val_loss is not None:
                    print(" ".join(f"{name} {cell}" for name, cell in zip(LOG_FORMATS, cells)), file=sys.stderr)
                losses, grad_norms = [], []
                started = time.perf_counter()

    save(args.output / WEIGHTS_FILE, unflatten(weights))


if __name__ == "__main__":
    main()
