"""Train a byte-level BPE tokenizer on text from parquet datasets."""

import argparse
import itertools
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

from bpe import NUM_BYTES, SPLIT, count_pieces, learn_merges

# Number of texts sent to a worker process at a time.
BATCH_SIZE = 1000


def fail(message):
    sys.exit(f"error: {message}")


def texts(directory, files, max_chars):
    seen = 0
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(columns=["text"]):
            for text in batch.column("text").to_pylist():
                if seen >= max_chars:
                    return
                seen += len(text)
                yield text
    raise ValueError(f"{directory} has only {seen} characters, need {max_chars}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="dataset directories")
    parser.add_argument("--chars-per-input", type=int, required=True, help="characters read from each")
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--special-tokens", nargs="+", required=True)
    parser.add_argument("--workers", type=int, required=True, help="processes that split and count text")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    num_merges = args.vocab_size - NUM_BYTES - len(args.special_tokens)
    if args.chars_per_input <= 0:
        fail("--chars-per-input must be positive")
    if num_merges <= 0:
        fail(f"--vocab-size must exceed {NUM_BYTES} bytes plus the special tokens")
    if args.workers <= 0:
        fail("--workers must be positive")
    if not args.output.parent.is_dir():
        fail(f"{args.output.parent} is not a directory")
    datasets = {directory: sorted(directory.rglob("*.parquet")) for directory in args.input}
    for directory, files in datasets.items():
        if not files:
            fail(f"no parquet files under {directory}")
        if "text" not in pq.read_schema(files[0]).names:
            fail(f"{files[0]} has no text column")

    corpus = (
        text
        for directory, files in datasets.items()
        for text in texts(directory, files, args.chars_per_input)
    )
    pieces = Counter()
    try:
        with Pool(args.workers) as pool:
            for counts in pool.imap_unordered(count_pieces, itertools.batched(corpus, BATCH_SIZE)):
                pieces.update(counts)
        print(f"learning {num_merges} merges from {len(pieces)} distinct pieces", file=sys.stderr)
        merges = learn_merges(pieces, num_merges)
    except ValueError as error:
        fail(error)
    tokenizer = {"pattern": SPLIT, "special_tokens": args.special_tokens, "merges": merges}
    args.output.write_text(json.dumps(tokenizer))


if __name__ == "__main__":
    main()
