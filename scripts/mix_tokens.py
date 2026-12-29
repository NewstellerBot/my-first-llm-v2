"""Shuffle whole documents from several token files into one training file and one validation file."""

import argparse
from pathlib import Path

import numpy as np

from bpe import Tokenizer
from tokenize_data import BOS
from train import TOKEN_TYPE, TRAIN_FILE, VAL_FILE, fail


def documents(path, wanted, bos):
    """Return the tokens of a file and the start and length of each whole document among its first wanted tokens."""
    tokens = np.memmap(path, dtype=TOKEN_TYPE, mode="r")
    if wanted > len(tokens):
        fail(f"{wanted} tokens were asked of {path}, which has {len(tokens)}")
    if tokens[0] != bos:
        fail(f"{path} does not start with a document marker")
    # The last document taken is the one in progress at the wanted token, so it is taken whole.
    later = np.flatnonzero(np.asarray(tokens[wanted:]) == bos)
    end = wanted + int(later[0]) if len(later) else len(tokens)
    starts = np.flatnonzero(np.asarray(tokens[:end]) == bos)
    return tokens, starts, np.diff(np.append(starts, end))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True, help=f"directories with {TRAIN_FILE} and {VAL_FILE}")
    parser.add_argument("--train-tokens", type=int, nargs="+", required=True, help="tokens to take from the start of each input's training file")
    parser.add_argument("--val-tokens", type=int, nargs="+", required=True, help="tokens to take from the start of each input's validation file")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, help="seed for the order of the documents")
    parser.add_argument("--output", type=Path, required=True, help=f"directory for the mixed {TRAIN_FILE} and {VAL_FILE}")
    args = parser.parse_args()

    for name in ("train_tokens", "val_tokens"):
        counts = getattr(args, name)
        if len(counts) != len(args.inputs):
            fail(f"--{name.replace('_', '-')} needs one number for each of the {len(args.inputs)} inputs")
        if min(counts) <= 0:
            fail(f"--{name.replace('_', '-')} must be positive")
    files = [args.tokenizer] + [directory / file for directory in args.inputs for file in (TRAIN_FILE, VAL_FILE)]
    for path in files:
        if not path.is_file() or not path.stat().st_size:
            fail(f"{path} is missing or empty")
    bos = Tokenizer(args.tokenizer).special_tokens[BOS]
    splits = {TRAIN_FILE: args.train_tokens, VAL_FILE: args.val_tokens}
    sources = {file: [documents(directory / file, wanted, bos) for directory, wanted in zip(args.inputs, counts)] for file, counts in splits.items()}

    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for file, parts in sources.items():
        source = np.concatenate([np.full(len(starts), index) for index, (_, starts, _) in enumerate(parts)])
        start = np.concatenate([starts for _, starts, _ in parts])
        length = np.concatenate([lengths for _, _, lengths in parts])
        order = rng.permutation(len(start))
        mixed = np.memmap(args.output / file, dtype=TOKEN_TYPE, mode="w+", shape=(int(length.sum()),))
        position = 0
        for index in order:
            size = int(length[index])
            mixed[position : position + size] = parts[source[index]][0][start[index] : start[index] + size]
            position += size
        mixed.flush()
        shares = ", ".join(f"{directory}: {int(lengths.sum())}" for directory, (_, _, lengths) in zip(args.inputs, parts))
        print(f"{args.output / file}: {position} tokens in {len(order)} documents ({shares})")


if __name__ == "__main__":
    main()
