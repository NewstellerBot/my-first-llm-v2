"""Pretrain the model: predict each next token of a tokenized dataset and adjust the weights to predict better."""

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
    forward_with_mtp,
    init,
    load,
    save,
    unflatten,
)
from optim import adam, muon

# Token ids are stored on disk as unsigned 16-bit integers and handed to the model as 32-bit ones.
TOKEN_TYPE = np.uint16
INDEX_TYPE = np.int32
MAX_TOKEN_ID = int(np.iinfo(TOKEN_TYPE).max)
# Token validation scans files in bounded chunks so large datasets are not loaded into memory at once.
TOKEN_CHECK_CHUNK = 64 * 1024 * 1024
# Prime token offset applied on wrapped epochs so repeated passes sample fresh window boundaries.
EPOCH_OFFSET = 337
# Precisions the model can compute in, and scalar types passed into the compiled training step.
PRECISIONS = {"bfloat16": jnp.bfloat16, "float32": jnp.float32}
STEP_TYPE = jnp.int32
SCALAR_TYPE = jnp.float32
# Flash attention only runs on a GPU in half precision with an even context length.
FLASH_BACKEND = "cudnn"
FLASH_PRECISION = "bfloat16"
FLASH_CONTEXT_MULTIPLE = 2
GPU_PLATFORM = "gpu"
# Token-vocabulary parameters, each routed to its own learning rate.
EMBEDDING = "embedding"
HEAD = "head"
HEAD_BIAS = "head_bias"
# Weights are matrices (two dimensions) or gains and biases (one dimension).
MATRIX_DIMS = 2
VECTOR_DIMS = 1
# Keeps gradient clipping from dividing by zero, and disables weight decay on one-dimensional weights.
GRAD_CLIP_EPS = 1e-6
NO_WEIGHT_DECAY = 0.0
# Files read from the data directory and written to the output directory.
TRAIN_FILE = "train.bin"
VAL_FILE = "val.bin"
WEIGHTS_FILE = "weights.npz"
CONFIG_FILE = "config.json"
LOG_FILE = "log.csv"
CONFIG_INDENT = 2
# Columns of the log and how each is written; a row covers the steps since the row before it.
LOG_FORMATS = {
    "step": "{}",
    "tokens": "{}",
    "seconds": "{:.1f}",
    "train_loss": "{:.4f}",
    "val_loss": "{:.4f}",
    "grad_norm": "{:.4f}",
    "lr_scale": "{:.4f}",
    "tokens_per_second": "{:.0f}",
}
# Written in place of the validation loss on rows without a validation check.
BLANK = ""
# A checkpoint is written under a temporary name and then renamed, so a crash never leaves half a file.
CHECKPOINT_SUFFIX = ".npz"
TEMP_SUFFIX = ".tmp.npz"
# Names inside a checkpoint: the weights, Muon's average, Adam's two averages, and the run's progress and log.
WEIGHT_KEY = "weight."
MOMENTUM_KEY = "momentum."
MEAN_KEY = "mean."
VARIANCE_KEY = "variance."
PROGRESS_KEY = "progress"
LOG_KEY = "log"
PROGRESS_FIELDS = ("step", "position", "positions", "seconds", "config")
# Value of --start for a run that begins from random weights; any other value names a trained model to begin from.
SCRATCH = "scratch"
# Settings a model to start from must share with the run, because they fix the shapes of its weights.
SHAPE_SETTINGS = ("num_layers", "num_heads", "width", "vocab_size")
# What can go wrong when reading a file that is not a whole checkpoint.
CHECKPOINT_ERRORS = (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile)


def fail(message):
    sys.exit(f"error: {message}")


def batch(tokens, start, batch_size, context_len):
    """Cut rows of context_len tokens from the stream; the targets are the same rows shifted by one token."""
    chunk = np.asarray(tokens[start : start + batch_size * context_len + 1], dtype=INDEX_TYPE)
    shape = (batch_size, context_len)
    return jnp.asarray(chunk[:-1].reshape(shape)), jnp.asarray(chunk[1:].reshape(shape))


def pick_sources(count, taken, weights):
    """Choose count source indices in smooth weighted order and return updated cumulative row counts."""
    counts = list(taken)
    total = sum(counts)
    picks = []
    for _ in range(count):
        total += 1
        chosen = max(range(len(weights)), key=lambda i: total * weights[i] - counts[i])
        counts[chosen] += 1
        picks.append(chosen)
    return picks, counts


def slice_window(tokens, row_index, context_len, mtp_tokens):
    """Read one context_len + mtp_tokens window from a memmap, shifting boundaries cleanly on wrapped epochs."""
    rows_per_epoch = (len(tokens) - mtp_tokens) // context_len
    epoch, slot = divmod(row_index, rows_per_epoch)
    shift = (epoch * EPOCH_OFFSET) % context_len if epoch and rows_per_epoch > 1 else 0
    offset = slot * context_len + shift
    if offset + context_len + mtp_tokens > len(tokens):
        offset -= context_len
    return np.asarray(tokens[offset : offset + context_len + mtp_tokens], dtype=INDEX_TYPE)


def step_windows(trains, positions, weights, accumulate, batch_size, context_len, mtp_tokens):
    """Cut one update's microbatch windows across weighted token streams and return updated per-source positions."""
    num_rows = accumulate * batch_size
    taken = [position // context_len for position in positions]
    picks, next_taken = pick_sources(num_rows, taken, weights)
    cursors = list(taken)
    windows = np.empty((num_rows, context_len + mtp_tokens), dtype=INDEX_TYPE)
    for index, source in enumerate(picks):
        windows[index] = slice_window(trains[source], cursors[source], context_len, mtp_tokens)
        cursors[source] += 1
    next_positions = [count * context_len for count in next_taken]
    return jnp.asarray(windows.reshape(accumulate, batch_size, context_len + mtp_tokens)), next_positions


def lr_scale(step, steps, warmup_steps, cooldown_steps):
    """Ramp the learning rate up over the first steps, hold it, then ramp it down to reach zero just after the last step."""
    warmup = step / warmup_steps if warmup_steps else 1.0
    cooldown = (steps - step + 1) / cooldown_steps if cooldown_steps else 1.0
    return min(warmup, 1.0, cooldown)


def check_tokens(path, tokens, start, needed, vocab_size):
    """Verify a token file has enough tokens and none outside the vocabulary, scanning in bounded chunks."""
    if needed > len(tokens):
        fail(f"this run needs {needed} tokens but {path} has {len(tokens)}")
    if vocab_size > MAX_TOKEN_ID:
        return
    for offset in range(start, needed, TOKEN_CHECK_CHUNK):
        chunk = tokens[offset : min(offset + TOKEN_CHECK_CHUNK, needed)]
        if int(chunk.max()) >= vocab_size:
            fail(f"{path} has token ids outside the tokenizer's vocabulary of {vocab_size}")


def validate_progress(path, progress, config, steps, step_tokens, num_sources, context_len):
    """Verify a checkpoint's saved progress has valid fields and matches this run's configuration."""
    if not isinstance(progress, dict) or any(field not in progress for field in PROGRESS_FIELDS):
        fail(f"{path} has malformed progress metadata")
    if not isinstance(progress["config"], dict):
        fail(f"{path} has malformed config metadata")
    changed = sorted(name for name in config.keys() | progress["config"].keys() if config.get(name) != progress["config"].get(name))
    if changed:
        fail(f"{path} was made with different settings ({', '.join(changed)}); delete it to start over")
    saved_step = progress["step"]
    if not isinstance(saved_step, int) or isinstance(saved_step, bool) or not 0 <= saved_step < steps:
        fail(f"{path} has an invalid step ({saved_step!r})")
    saved_position = progress["position"]
    if not isinstance(saved_position, int) or isinstance(saved_position, bool) or saved_position != saved_step * step_tokens:
        fail(f"{path} has an invalid token position ({saved_position!r})")
    saved_positions = progress["positions"]
    if (
        not isinstance(saved_positions, list)
        or len(saved_positions) != num_sources
        or any(not isinstance(pos, int) or isinstance(pos, bool) or pos < 0 or pos % context_len for pos in saved_positions)
        or sum(saved_positions) != saved_position
    ):
        fail(f"{path} has invalid per-source positions ({saved_positions!r})")
    saved_seconds = progress["seconds"]
    if not isinstance(saved_seconds, (int, float)) or isinstance(saved_seconds, bool) or not math.isfinite(saved_seconds) or saved_seconds < 0:
        fail(f"{path} has invalid elapsed seconds ({saved_seconds!r})")


def save_checkpoint(path, weights, state, progress, rows):
    """Write all a run needs to continue: the weights, the optimizers' averages, how far it got, and the log so far."""
    arrays = {WEIGHT_KEY + name: weight for name, weight in weights.items()}
    for name, averages in state.items():
        if isinstance(averages, tuple):
            arrays[MEAN_KEY + name], arrays[VARIANCE_KEY + name] = averages
        else:
            arrays[MOMENTUM_KEY + name] = averages
    arrays |= {PROGRESS_KEY: json.dumps(progress), LOG_KEY: "\n".join(rows)}
    temp = path.with_suffix(TEMP_SUFFIX)
    np.savez(temp, **arrays)
    temp.replace(path)


def load_checkpoint(path, weights, state):
    """Read a checkpoint's weights and averages, laid out like the ones given, and its log rows."""
    with np.load(path) as saved:
        loaded_weights = {}
        for name, template in weights.items():
            array = jnp.asarray(saved[WEIGHT_KEY + name])
            if array.shape != template.shape or array.dtype != template.dtype:
                raise ValueError(f"weight {name} has shape {array.shape} and dtype {array.dtype}, expected {template.shape} and {template.dtype}")
            loaded_weights[name] = array
        loaded_state = {}
        for name, averages in state.items():
            if isinstance(averages, tuple):
                mean, variance = jnp.asarray(saved[MEAN_KEY + name]), jnp.asarray(saved[VARIANCE_KEY + name])
                if mean.shape != averages[0].shape or mean.dtype != averages[0].dtype or variance.shape != averages[1].shape or variance.dtype != averages[1].dtype:
                    raise ValueError(f"optimizer state for {name} does not match expected shape or dtype")
                loaded_state[name] = (mean, variance)
            else:
                momentum = jnp.asarray(saved[MOMENTUM_KEY + name])
                if momentum.shape != averages.shape or momentum.dtype != averages.dtype:
                    raise ValueError(f"optimizer state for {name} does not match expected shape or dtype")
                loaded_state[name] = momentum
        rows = str(saved[LOG_KEY]).split("\n")
    if not rows or rows[0] != ",".join(LOG_FORMATS):
        raise ValueError("checkpoint log header does not match")
    return loaded_weights, loaded_state, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True, help=f"one or more directories with {TRAIN_FILE} and {VAL_FILE}")
    parser.add_argument("--data-weights", type=float, nargs="+", required=True, help="relative sampling weight for each --data directory")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help=f"directory for {WEIGHTS_FILE}, {CONFIG_FILE} and {LOG_FILE}")
    parser.add_argument("--num-layers", type=int, required=True)
    parser.add_argument("--num-heads", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--residual-streams", type=int, required=True, help="parallel residual streams (1 for standard, >1 for mHC)")
    parser.add_argument("--engram-slots", type=int, required=True, help="Engram N-gram hash slots per head (0 to disable)")
    parser.add_argument("--mtp-tokens", type=int, required=True, help="prediction horizon (1 for standard next-token, >1 for MTP)")
    parser.add_argument("--mtp-weight", type=float, required=True, help="loss weight for MTP heads (0.0 when --mtp-tokens 1)")
    parser.add_argument("--context-len", type=int, required=True, help="tokens per row")
    parser.add_argument("--rotary-base", type=float, required=True, help="rotary wavelengths run from 2 pi to 2 pi times this many tokens")
    parser.add_argument("--attention-scale", type=float, required=True, help="multiplies the match of normalized queries and keys; higher is sharper")
    parser.add_argument("--start", required=True, help=f"{SCRATCH!r} for random weights, or the directory of a trained model to continue from")
    parser.add_argument("--batch-size", type=int, required=True, help="rows per forward pass")
    parser.add_argument("--accumulate", type=int, required=True, help="forward passes per weight update")
    parser.add_argument("--steps", type=int, required=True, help="weight updates")
    parser.add_argument("--precision", choices=PRECISIONS, required=True)
    parser.add_argument("--attention", choices=ATTENTION_BACKENDS, required=True)
    parser.add_argument("--block-memory", choices=BLOCK_MEMORY, required=True, help="keep block activations or recompute in backward")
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
    parser.add_argument("--seed", type=int, required=True, help=f"seed for the starting weights; unused unless --start is {SCRATCH!r}")
    parser.add_argument("--checkpoint", type=Path, required=True, help="file the run saves its state to; if it exists, the run continues from it")
    parser.add_argument("--checkpoint-every", type=int, required=True, help="steps between checkpoints")
    args = parser.parse_args()

    positive = ("num_layers", "num_heads", "width", "residual_streams", "mtp_tokens", "context_len", "batch_size", "accumulate", "steps", "matrix_lr")
    positive += ("embedding_lr", "head_lr", "vector_lr", "grad_clip", "log_every", "eval_every", "val_tokens", "checkpoint_every")
    positive += ("attention_scale",)
    for name in positive:
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            fail(f"--{name.replace('_', '-')} must be positive")
    for name in ("engram_slots", "mtp_weight", "muon_weight_decay", "adam_weight_decay", "warmup_steps", "cooldown_steps"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            fail(f"--{name.replace('_', '-')} must not be negative")
    if len(args.data_weights) != len(args.data):
        fail("--data-weights must have the same number of entries as --data")
    if any(not math.isfinite(weight) or weight <= 0 for weight in args.data_weights):
        fail("--data-weights entries must all be finite and positive")
    weight_total = sum(args.data_weights)
    data_weights = [weight / weight_total for weight in args.data_weights]
    if args.mtp_tokens == DEFAULT_MTP_TOKENS and args.mtp_weight > 0:
        fail("--mtp-weight must be 0 when --mtp-tokens is 1")
    if args.mtp_tokens > DEFAULT_MTP_TOKENS and args.mtp_weight <= 0:
        fail("--mtp-weight must be positive when --mtp-tokens > 1")
    if not math.isfinite(args.rotary_base) or args.rotary_base <= 1:
        fail("--rotary-base must be above 1")
    if args.eval_every % args.log_every:
        fail("--eval-every must be a multiple of --log-every")
    if args.checkpoint_every % args.eval_every:
        fail("--checkpoint-every must be a multiple of --eval-every")
    if args.checkpoint.suffix != CHECKPOINT_SUFFIX:
        fail(f"--checkpoint must end in {CHECKPOINT_SUFFIX}")
    if args.checkpoint.exists() and not args.checkpoint.is_file():
        fail(f"{args.checkpoint} is not a regular file")
    if args.warmup_steps + args.cooldown_steps > args.steps:
        fail("--warmup-steps plus --cooldown-steps must not exceed --steps")
    if args.attention == FLASH_BACKEND:
        if args.precision != FLASH_PRECISION:
            fail(f"--attention {FLASH_BACKEND} needs --precision {FLASH_PRECISION}")
        if args.context_len % FLASH_CONTEXT_MULTIPLE:
            fail(f"--attention {FLASH_BACKEND} needs a --context-len divisible by {FLASH_CONTEXT_MULTIPLE}")
        if jax.devices()[0].platform != GPU_PLATFORM:
            fail(f"--attention {FLASH_BACKEND} needs a GPU")
    batch_tokens = args.batch_size * args.context_len
    step_tokens = args.accumulate * batch_tokens
    train_tokens = args.steps * step_tokens
    if args.val_tokens % batch_tokens:
        fail(f"--val-tokens must be a multiple of batch size times context length ({batch_tokens})")
    start_files = () if args.start == SCRATCH else (Path(args.start) / WEIGHTS_FILE, Path(args.start) / CONFIG_FILE)
    data_files = [path for directory in args.data for path in (directory / TRAIN_FILE, directory / VAL_FILE)]
    for path in (args.tokenizer, *data_files, *start_files):
        if not path.is_file() or not path.stat().st_size:
            fail(f"{path} is missing or empty")

    tokenizer = Tokenizer(args.tokenizer)
    vocab_size = len(tokenizer.tokens)
    engram_canon = build_engram_canon_map(tokenizer) if args.engram_slots > 0 else None
    try:
        # Training works on a flat dictionary from each weight's name to its array.
        weights = flatten(
            init(
                jax.random.key(args.seed),
                vocab_size,
                args.num_layers,
                args.width,
                args.residual_streams,
                args.engram_slots,
                args.mtp_tokens,
            )
        )
    except ValueError as error:
        fail(f"the model rejected these settings: {error}")
    num_params = sum(weight.size for weight in weights.values())
    def serialize(value):
        """Convert Path or list of Paths into JSON-safe strings."""
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, list):
            return [str(item) if isinstance(item, Path) else item for item in value]
        return value

    config = {name: serialize(value) for name, value in vars(args).items()}
    config |= {"vocab_size": vocab_size, "num_params": num_params}
    progress = {"step": 0, "position": 0, "positions": [0] * len(args.data), "seconds": 0.0, "config": config}
    resuming = args.checkpoint.is_file()
    if args.start != SCRATCH:
        # The trained model must have exactly the weights this run would have made for itself.
        try:
            started_config = json.loads((Path(args.start) / CONFIG_FILE).read_text())
        except (OSError, ValueError) as error:
            fail(f"{Path(args.start) / CONFIG_FILE} is not readable: {error}")
        if not isinstance(started_config, dict):
            fail(f"{Path(args.start) / CONFIG_FILE} must contain a JSON object")
        expected = {**vars(args), "vocab_size": vocab_size}
        differing = [name for name in SHAPE_SETTINGS if started_config.get(name) != expected[name]]
        for name, default in (
            ("residual_streams", DEFAULT_STREAMS),
            ("engram_slots", DEFAULT_ENGRAM_SLOTS),
            ("mtp_tokens", DEFAULT_MTP_TOKENS),
        ):
            if started_config.get(name, default) != getattr(args, name):
                differing.append(name)
        if differing:
            fail(f"{args.start} was trained with different settings ({', '.join(differing)})")
        if not resuming:
            try:
                trained = flatten(load(Path(args.start) / WEIGHTS_FILE))
            except CHECKPOINT_ERRORS as error:
                fail(f"{Path(args.start) / WEIGHTS_FILE} is not readable: {error}")
            if {name: (w.shape, w.dtype) for name, w in trained.items()} != {name: (w.shape, w.dtype) for name, w in weights.items()}:
                fail(f"the weights in {args.start} do not have the shapes and dtypes these settings need")
            weights = trained
    if resuming:
        try:
            with np.load(args.checkpoint) as saved:
                progress = json.loads(str(saved[PROGRESS_KEY]))
        except CHECKPOINT_ERRORS as error:
            fail(f"{args.checkpoint} is not a readable checkpoint: {error}")
        validate_progress(args.checkpoint, progress, config, args.steps, step_tokens, len(args.data), args.context_len)

    trains = [np.memmap(directory / TRAIN_FILE, dtype=TOKEN_TYPE, mode="r") for directory in args.data]
    vals = [np.memmap(directory / VAL_FILE, dtype=TOKEN_TYPE, mode="r") for directory in args.data]
    min_train_tokens = args.context_len + args.mtp_tokens
    for directory, stream in zip(args.data, trains):
        if len(stream) < min_train_tokens:
            fail(f"{directory / TRAIN_FILE} has {len(stream)} tokens, fewer than one window of {min_train_tokens}")
    if len(trains) == 1:
        check_tokens(args.data[0] / TRAIN_FILE, trains[0], progress["positions"][0], train_tokens + args.mtp_tokens, vocab_size)
    else:
        for directory, stream, start_pos, weight in zip(args.data, trains, progress["positions"], data_weights):
            needed = math.ceil(train_tokens * weight) + args.context_len + args.mtp_tokens
            if needed <= len(stream):
                check_tokens(directory / TRAIN_FILE, stream, start_pos, needed, vocab_size)
            else:
                check_tokens(directory / TRAIN_FILE, stream, 0, len(stream), vocab_size)
    _, val_counts = pick_sources(args.val_tokens // batch_tokens, [0] * len(vals), data_weights)
    for directory, stream, count in zip(args.data, vals, val_counts):
        if count > 0:
            check_tokens(directory / VAL_FILE, stream, 0, count * batch_tokens + 1, vocab_size)

    dtype = PRECISIONS[args.precision]
    recompute = args.block_memory == RECOMPUTE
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
    rows = [",".join(LOG_FORMATS)]
    if resuming:
        try:
            weights, state, rows = load_checkpoint(args.checkpoint, weights, state)
        except CHECKPOINT_ERRORS as error:
            fail(f"{args.checkpoint} is not a readable checkpoint: {error}")
        print(f"continuing from step {progress['step']} of {args.checkpoint}", file=sys.stderr)

    def token_ce(scores, target_ids):
        """Mean next-token cross-entropy loss for scores (B, T, V) and targets (B, T)."""
        target = jnp.take_along_axis(scores, target_ids[..., None], axis=-1)[..., 0]
        return jnp.mean(jax.nn.logsumexp(scores, axis=-1) - target)

    def eval_loss_fn(weights, x, y):
        """Standard next-token cross-entropy on the main trunk for apples-to-apples validation."""
        scores = forward(unflatten(weights), x, args.num_heads, dtype, args.attention, args.rotary_base, args.attention_scale, engram_canon)
        return token_ce(scores, y)

    def train_loss_fn(weights, window):
        """Return (total_loss, main_loss) combining main next-token CE with optional weighted MTP CE."""
        scores_list = forward_with_mtp(
            unflatten(weights),
            window[:, :-1],
            args.num_heads,
            dtype,
            args.attention,
            args.rotary_base,
            args.attention_scale,
            recompute,
            engram_canon,
        )
        main_loss = token_ce(scores_list[0], window[:, 1 : args.context_len + 1])
        if args.mtp_tokens == DEFAULT_MTP_TOKENS:
            return main_loss, main_loss
        mtp_losses = [
            token_ce(scores_list[depth], window[:, 1 + depth : args.context_len + 1 + depth])
            for depth in range(1, args.mtp_tokens)
        ]
        total_loss = main_loss + SCALAR_TYPE(args.mtp_weight) * (sum(mtp_losses) / len(mtp_losses))
        return total_loss, main_loss

    grad_fn = jax.value_and_grad(train_loss_fn, has_aux=True)

    @jax.jit(donate_argnums=(0, 1))
    def train_step(weights, state, windows, step, scale):
        """Accumulate microbatch gradients, clip their norm, and apply one optimizer update."""
        def accumulate_step(carry, window):
            grads, loss_sum = carry
            (_, main_loss), batch_grads = grad_fn(weights, window)
            return (jax.tree.map(jnp.add, grads, batch_grads), loss_sum + main_loss), None

        zero_grads = jax.tree.map(jnp.zeros_like, weights)
        (grads, loss_sum), _ = jax.lax.scan(accumulate_step, (zero_grads, SCALAR_TYPE(0.0)), windows)
        grads = jax.tree.map(lambda grad: grad / args.accumulate, grads)
        loss = loss_sum / args.accumulate
        grad_norm = jnp.sqrt(sum(jnp.sum(jnp.square(grad)) for grad in grads.values()))
        clip = jnp.minimum(1.0, args.grad_clip / (grad_norm + GRAD_CLIP_EPS))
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
    sample_windows, _ = step_windows(trains, progress["positions"], data_weights, args.accumulate, args.batch_size, args.context_len, args.mtp_tokens)
    try:
        # Compiling before the timer starts catches model errors without donating weights and keeps compile time out of the log.
        compiled_step = train_step.lower(weights, state, sample_windows, STEP_TYPE(1), SCALAR_TYPE(1.0)).compile()
    except (ValueError, NotImplementedError) as error:
        fail(f"the model rejected these settings: {error}")

    print(f"{num_params} parameters, {step_tokens} tokens per step, {train_tokens} tokens in total", file=sys.stderr, flush=True)
    if len(trains) > 1:
        mix_summary = ", ".join(
            f"{directory.name} {weight:.0%} ({train_tokens * weight / len(stream):.2f} ep)"
            for directory, stream, weight in zip(args.data, trains, data_weights)
        )
        print(f"data mix: {mix_summary}", file=sys.stderr, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # The settings are written before training so a run can be followed, and traced back, while it is going.
    (args.output / CONFIG_FILE).write_text(json.dumps(config, indent=CONFIG_INDENT) + "\n")
    with open(args.output / LOG_FILE, "w") as log:
        print("\n".join(rows), file=log, flush=True)
        position, positions, seconds, losses, grad_norms = progress["position"], list(progress["positions"]), progress["seconds"], [], []
        started = time.perf_counter()
        for step in range(progress["step"] + 1, args.steps + 1):
            windows, positions = step_windows(trains, positions, data_weights, args.accumulate, args.batch_size, args.context_len, args.mtp_tokens)
            position += step_tokens
            scale = lr_scale(step, args.steps, args.warmup_steps, args.cooldown_steps)
            weights, state, loss, grad_norm = compiled_step(weights, state, windows, STEP_TYPE(step), SCALAR_TYPE(scale))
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
                val_loss, per_source = None, []
                if step % args.eval_every == 0 or last:
                    all_val_losses = []
                    for directory, stream, count in zip(args.data, vals, val_counts):
                        if not count:
                            continue
                        src_losses = [
                            float(evaluate_batch(weights, *batch(stream, idx * batch_tokens, args.batch_size, args.context_len)))
                            for idx in range(count)
                        ]
                        all_val_losses.extend(src_losses)
                        per_source.append(f"val_{directory.name} {sum(src_losses) / len(src_losses):.4f}")
                    val_loss = sum(all_val_losses) / len(all_val_losses)
                row = (step, position, seconds, sum(step_losses) / len(step_losses), val_loss, max(step_grad_norms), scale, len(step_losses) * step_tokens / lap)
                cells = [BLANK if value is None else form.format(value) for form, value in zip(LOG_FORMATS.values(), row)]
                rows.append(",".join(cells))
                print(rows[-1], file=log, flush=True)
                summary = " ".join(f"{name} {cell}" for name, cell in zip(LOG_FORMATS, cells) if cell)
                if len(per_source) > 1:
                    summary += " | " + " ".join(per_source)
                print(summary, file=sys.stderr, flush=True)
                if step % args.checkpoint_every == 0 and not last:
                    save_checkpoint(
                        args.checkpoint,
                        weights,
                        state,
                        {"step": step, "position": position, "positions": positions, "seconds": seconds, "config": config},
                        rows,
                    )
                    print(f"checkpoint saved at step {step} -> {args.checkpoint}", file=sys.stderr, flush=True)
                losses, grad_norms = [], []
                started = time.perf_counter()

    save(args.output / WEIGHTS_FILE, unflatten(weights))
    # A finished run has no use for its checkpoint, and leaving it would make the next run continue from it.
    args.checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
