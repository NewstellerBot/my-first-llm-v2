"""Repair weight pathologies in a pretrained model without changing its weight schema."""

import argparse
import json
import math
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

from bpe import Tokenizer
import model
from tokenize_data import BOS
from train import CONFIG_FILE, WEIGHTS_FILE, fail

# Binary flag choices for optional repair passes.
YES = "yes"
NO = "no"
TOGGLE_CHOICES = (YES, NO)
# Noise scale relative to active embedding RMS when re-initializing unused special tokens.
TOKEN_NOISE_SCALE = 0.1
# Lower bound on gain magnitude when folding RMSNorm gains into downstream matrices.
MIN_GAIN = 1e-6
# Storage and high-precision compute dtypes for weight repairs.
WEIGHT_DTYPE = np.float32
COMPUTE_DTYPE = np.float64
# Config keys required to validate the model's weight schema.
CONFIG_SETTINGS = ("vocab_size", "num_layers", "width")
# Attention input projections whose rows absorb attention_gain.
ATTENTION_PROJECTIONS = ("query", "key", "value")
# Errors caught when reading config, tokenizer, or weight files.
CONFIG_ERRORS = (OSError, json.JSONDecodeError, TypeError, ValueError)
TOKENIZER_ERRORS = (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError)
WEIGHTS_ERRORS = (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile)


def expected_shapes(vocab_size, num_layers, width):
    """Return the exact array shape expected for every flattened weight name."""
    hidden = model.MLP_RATIO * width
    shapes = {
        "embedding": (vocab_size, width),
        "embedding_gain": (width,),
        "head_gain": (width,),
        "head": (width, vocab_size),
        "head_bias": (vocab_size,),
    }
    block_shapes = {
        "attention_gain": (width,),
        "query": (width, width),
        "query_bias": (width,),
        "key": (width, width),
        "key_bias": (width,),
        "value": (width, width),
        "value_bias": (width,),
        "output": (width, width),
        "output_bias": (width,),
        "mlp_gain": (width,),
        "expand": (width, hidden),
        "expand_bias": (hidden,),
        "shrink": (hidden, width),
        "shrink_bias": (width,),
    }
    for index in range(num_layers):
        for name, shape in block_shapes.items():
            shapes[f"{model.BLOCK_PREFIX}{index}.{name}"] = shape
    return shapes


def load_weights(path, shapes):
    """Read and validate a weights archive against its expected names, shapes, and finiteness."""
    try:
        with np.load(path) as saved:
            missing = sorted(set(shapes) - set(saved.files))
            extra = sorted(set(saved.files) - set(shapes))
            if missing or extra:
                fail(f"{path} weight keys do not match config (missing: {missing}, extra: {extra})")
            arrays = {}
            for name, expected in shapes.items():
                raw = saved[name]
                if not np.issubdtype(raw.dtype, np.floating):
                    fail(f"{path} array {name} must be floating-point, got {raw.dtype}")
                if raw.shape != expected:
                    fail(f"{path} array {name} has shape {raw.shape}, expected {expected}")
                if not np.all(np.isfinite(raw)):
                    fail(f"{path} array {name} contains non-finite values")
                arrays[name] = np.array(raw, dtype=WEIGHT_DTYPE, copy=True)
    except WEIGHTS_ERRORS as error:
        fail(f"{path} is not a readable weights file: {error}")
    return model.unflatten(arrays)


def max_abs_gains(params):
    """Return the maximum absolute attention, MLP, and head RMSNorm gains."""
    attention = max(float(np.max(np.abs(block["attention_gain"]))) for block in params["blocks"])
    mlp = max(float(np.max(np.abs(block["mlp_gain"]))) for block in params["blocks"])
    head = float(np.max(np.abs(params["head_gain"])))
    return attention, mlp, head


def reset_unused_tokens(params, reset_ids, rng):
    """Re-initialize unused special token embeddings and head parameters from active token statistics."""
    embedding = params["embedding"]
    head = params["head"]
    head_bias = params["head_bias"]
    active_mask = np.ones(embedding.shape[0], dtype=bool)
    active_mask[reset_ids] = False
    if not np.any(active_mask):
        fail("no active tokens remain after excluding unused special tokens")
    active_embeddings = embedding[active_mask].astype(COMPUTE_DTYPE)
    mean_emb = np.mean(active_embeddings, axis=0)
    active_rms = math.sqrt(float(np.mean(np.square(active_embeddings))))
    if active_rms <= 0:
        fail("active token embeddings have zero RMS")
    new_head_bias = float(np.median(head_bias[active_mask].astype(COMPUTE_DTYPE)))
    width = embedding.shape[1]
    for token_id in reset_ids:
        vector = mean_emb + TOKEN_NOISE_SCALE * active_rms * rng.standard_normal(width)
        vector_rms = math.sqrt(float(np.mean(np.square(vector))))
        if vector_rms <= 0:
            fail(f"generated zero-RMS embedding for token {token_id}")
        embedding[token_id] = (vector * (active_rms / vector_rms)).astype(WEIGHT_DTYPE)
        head[:, token_id] = 0.0
        head_bias[token_id] = WEIGHT_DTYPE(new_head_bias)
    return len(reset_ids), active_rms, new_head_bias


def fold_gain(gain, matrices):
    """Fold RMSNorm gain magnitudes into downstream matrices while preserving the exact forward pass."""
    gain_f64 = gain.astype(COMPUTE_DTYPE)
    scale = np.maximum(np.abs(gain_f64), MIN_GAIN)
    new_gain = (gain_f64 / scale).astype(WEIGHT_DTYPE)
    new_matrices = [(matrix.astype(COMPUTE_DTYPE) * scale[:, None]).astype(WEIGHT_DTYPE) for matrix in matrices]
    return new_gain, new_matrices


def rescale_gains(params):
    """Fold block and head RMSNorm gains into their downstream weight matrices, leaving embedding_gain untouched."""
    for block in params["blocks"]:
        new_attn_gain, projections = fold_gain(block["attention_gain"], [block[name] for name in ATTENTION_PROJECTIONS])
        block["attention_gain"] = new_attn_gain
        for name, matrix in zip(ATTENTION_PROJECTIONS, projections):
            block[name] = matrix
        block["mlp_gain"], (block["expand"],) = fold_gain(block["mlp_gain"], [block["expand"]])
    params["head_gain"], (params["head"],) = fold_gain(params["head_gain"], [params["head"]])


def revive_mlp_neurons(params, threshold, rng):
    """Re-initialize dead MLP neurons whose shrink row norm falls below threshold."""
    width = params["embedding"].shape[1]
    scale = math.sqrt(model.MATRIX_VARIANCE / width)
    revived_total = 0
    revived_layers = 0
    for block in params["blocks"]:
        norms = np.linalg.norm(block["shrink"].astype(COMPUTE_DTYPE), axis=-1)
        dead = np.flatnonzero(norms < threshold)
        if not len(dead):
            continue
        revived_layers += 1
        revived_total += len(dead)
        block["expand"][:, dead] = (scale * rng.standard_normal((len(dead), width)).T).astype(WEIGHT_DTYPE)
        block["expand_bias"][dead] = 0.0
        block["shrink"][dead, :] = 0.0
    return revived_total, revived_layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help=f"source model directory with {WEIGHTS_FILE} and {CONFIG_FILE}")
    parser.add_argument("--output", type=Path, required=True, help=f"destination model directory for repaired {WEIGHTS_FILE} and {CONFIG_FILE}")
    parser.add_argument("--tokenizer", type=Path, required=True, help="tokenizer.json matching the model")
    parser.add_argument("--reset-unused-tokens", choices=TOGGLE_CHOICES, required=True, help="re-initialize non-BOS special token embeddings and head weights")
    parser.add_argument("--rescale-gains", choices=TOGGLE_CHOICES, required=True, help="fold extreme attention, MLP, and head RMSNorm gains into downstream matrices")
    parser.add_argument("--revive-threshold", type=float, required=True, help="re-initialize MLP neurons with shrink row L2 norm below this (0 disables revival)")
    parser.add_argument("--seed", type=int, required=True, help="NumPy RNG seed for token perturbation and revived neuron init")
    args = parser.parse_args()

    if not math.isfinite(args.revive_threshold) or args.revive_threshold < 0:
        fail("--revive-threshold must be finite and non-negative")
    if args.input.resolve() == args.output.resolve():
        fail("--output must not resolve to the same path as --input")
    if args.output.exists() and not args.output.is_dir():
        fail(f"{args.output} exists and is not a directory")
    config_path = args.input / CONFIG_FILE
    weights_path = args.input / WEIGHTS_FILE
    for path in (args.tokenizer, weights_path, config_path):
        if not path.is_file() or not path.stat().st_size:
            fail(f"{path} is missing or empty")
    try:
        config = json.loads(config_path.read_text())
    except CONFIG_ERRORS as error:
        fail(f"{config_path} is not valid JSON: {error}")
    if not isinstance(config, dict):
        fail(f"{config_path} must contain a JSON object")
    for name in CONFIG_SETTINGS:
        value = config.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            fail(f"{config_path} must have a positive integer for {name!r}")
    try:
        tokenizer = Tokenizer(args.tokenizer)
    except TOKENIZER_ERRORS as error:
        fail(f"{args.tokenizer} is not a readable tokenizer: {error}")
    if BOS not in tokenizer.special_tokens:
        fail(f"{args.tokenizer} has no {BOS} token")
    vocab_size = config["vocab_size"]
    if len(tokenizer.tokens) != vocab_size:
        fail(f"the tokenizer has {len(tokenizer.tokens)} tokens but the model config has {vocab_size}")
    num_layers = config["num_layers"]
    width = config["width"]
    params = load_weights(weights_path, expected_shapes(vocab_size, num_layers, width))

    rng = np.random.default_rng(args.seed)
    reset_ids = sorted(token_id for token, token_id in tokenizer.special_tokens.items() if token != BOS)
    before_attn, before_mlp, before_head = max_abs_gains(params)

    if args.reset_unused_tokens == YES:
        reset_count, active_rms, new_head_bias = reset_unused_tokens(params, reset_ids, rng)
        token_summary = f"reset {reset_count} special tokens (embedding rms {active_rms:.4f}, head_bias {new_head_bias:.4f})"
    else:
        token_summary = "skipped"

    # Fold gains before reviving MLP neurons so newly initialized expand columns match unit-magnitude mlp_gain.
    if args.rescale_gains == YES:
        rescale_gains(params)
    after_attn, after_mlp, after_head = max_abs_gains(params)

    total_neurons = num_layers * model.MLP_RATIO * width
    if args.revive_threshold > 0:
        revived_total, revived_layers = revive_mlp_neurons(params, args.revive_threshold, rng)
        revive_summary = f"revived {revived_total}/{total_neurons} neurons across {revived_layers}/{num_layers} layers (threshold {args.revive_threshold:g})"
    else:
        revive_summary = "skipped (threshold 0)"

    args.output.mkdir(parents=True, exist_ok=True)
    model.save(args.output / WEIGHTS_FILE, params)
    shutil.copyfile(config_path, args.output / CONFIG_FILE)

    print(f"unused tokens: {token_summary}", file=sys.stderr)
    gain_note = "" if args.rescale_gains == YES else " (skipped)"
    print(
        f"gains (max abs){gain_note}: attention {before_attn:.4f} -> {after_attn:.4f}, "
        f"mlp {before_mlp:.4f} -> {after_mlp:.4f}, head {before_head:.4f} -> {after_head:.4f}",
        file=sys.stderr,
    )
    print(f"mlp revival: {revive_summary}", file=sys.stderr)


if __name__ == "__main__":
    main()
