"""Generate text: continue each prompt one token at a time with a trained model."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from bpe import Tokenizer
from model import ATTENTION_BACKENDS, forward, load
from tokenize_data import BOS
from train import CONFIG_FILE, FLASH_BACKEND, FLASH_PRECISION, GPU_PLATFORM, INDEX_TYPE, PRECISIONS, WEIGHTS_FILE, fail

# Settings a model's config must carry for it to be run.
MODEL_SETTINGS = ("vocab_size", "context_len", "num_heads", "rotary_base", "attention_scale")
# Flash attention requires the context length to be a multiple of this.
FLASH_CONTEXT_MULTIPLE = 2
# Printed between the outputs of different prompts.
SEPARATOR = "-" * 80


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help=f"directory with {WEIGHTS_FILE} and {CONFIG_FILE}")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", nargs="+", required=True, help="one or more texts to continue")
    parser.add_argument("--max-tokens", type=int, required=True, help="most tokens to add to each prompt")
    parser.add_argument("--temperature", type=float, required=True, help="below 1 plays safe, above 1 takes more risks")
    parser.add_argument("--top-k", type=int, required=True, help="pick among this many most likely tokens")
    parser.add_argument("--seed", type=int, required=True, help="seed for the random picks")
    parser.add_argument("--precision", choices=PRECISIONS, required=True)
    parser.add_argument("--attention", choices=ATTENTION_BACKENDS, required=True)
    args = parser.parse_args()

    for path in (args.tokenizer, args.model / WEIGHTS_FILE, args.model / CONFIG_FILE):
        if not path.is_file() or not path.stat().st_size:
            fail(f"{path} is missing or empty")
    if args.max_tokens <= 0:
        fail("--max-tokens must be positive")
    if args.temperature <= 0:
        fail("--temperature must be positive")
    if args.attention == FLASH_BACKEND:
        if args.precision != FLASH_PRECISION:
            fail(f"--attention {FLASH_BACKEND} needs --precision {FLASH_PRECISION}")
        if jax.devices()[0].platform != GPU_PLATFORM:
            fail(f"--attention {FLASH_BACKEND} needs a GPU")
    config = json.loads((args.model / CONFIG_FILE).read_text())
    missing = [name for name in MODEL_SETTINGS if name not in config]
    if missing:
        fail(f"{args.model / CONFIG_FILE} lacks {', '.join(missing)}")
    if args.attention == FLASH_BACKEND and config["context_len"] % FLASH_CONTEXT_MULTIPLE:
        fail(f"--attention {FLASH_BACKEND} needs an even context_len")
    tokenizer = Tokenizer(args.tokenizer)
    if len(tokenizer.tokens) != config["vocab_size"]:
        fail(f"the tokenizer has {len(tokenizer.tokens)} tokens but the model was trained with {config['vocab_size']}")
    if not 1 <= args.top_k <= config["vocab_size"]:
        fail(f"--top-k must be between 1 and the vocabulary size ({config['vocab_size']})")
    # Every document the model saw started with this token, so every prompt does too.
    bos = tokenizer.special_tokens[BOS]
    prompts = [[bos] + tokenizer.encode(prompt) for prompt in args.prompt]
    for text, ids in zip(args.prompt, prompts):
        if len(ids) + args.max_tokens > config["context_len"]:
            fail(f"prompt {text!r} has {len(ids)} tokens; with --max-tokens it exceeds the model's context of {config['context_len']}")

    params = load(args.model / WEIGHTS_FILE)

    @jax.jit
    def next_scores(params, ids, last):
        """Score every possible token after position last; the padding beyond it is invisible from there."""
        return forward(params, ids, config["num_heads"], PRECISIONS[args.precision], args.attention, config["rotary_base"], config["attention_scale"])[0, last]

    rng = np.random.default_rng(args.seed)
    for ids in prompts:
        # The row is padded to a fixed length so the model is compiled only once.
        row = np.zeros((1, config["context_len"]), dtype=INDEX_TYPE)
        for _ in range(args.max_tokens):
            row[0, : len(ids)] = ids
            scores = np.asarray(next_scores(params, jnp.asarray(row), len(ids) - 1), dtype=np.float64) / args.temperature
            likeliest = np.argsort(scores)[-args.top_k :]
            # Softmax over the kept tokens: higher scores are exponentially more likely to be picked.
            chances = np.exp(scores[likeliest] - scores[likeliest].max())
            token = int(rng.choice(likeliest, p=chances / chances.sum()))
            # The model predicting a new document means this one is finished.
            if token == bos:
                break
            ids.append(token)
        print(tokenizer.decode(ids[1:]))
        print(SEPARATOR)


if __name__ == "__main__":
    main()
