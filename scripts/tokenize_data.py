"""Encode a parquet dataset into flat files of token ids, one for training and one for validation."""

import argparse
import sys
from array import array
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

from bpe import Tokenizer

# Token ids are stored as unsigned 16-bit integers, so the vocabulary must fit in them.
ID_TYPE = "H"
MAX_VOCAB = 2**16
# Marks the start of every document.
BOS = "<|bos|>"


def fail(message):
    sys.exit(f"error: {message}")


def load_tokenizer(path):
    """Give each worker process its own tokenizer."""
    global tokenizer
    tokenizer = Tokenizer(path)


def encode_group(task):
    """Encode one row group of one file, with a marker before each document."""
    file, group = task
    bos = tokenizer.special_tokens[BOS]
    ids = array(ID_TYPE)
    for text in pq.ParquetFile(file).read_row_group(group, columns=["text"]).column("text").to_pylist():
        ids.append(bos)
        ids.extend(tokenizer.encode(text))
    return ids.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="dataset directory")
    parser.add_argument("--val-file", type=Path, required=True, help="file held out for validation, relative to --input")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True, help="processes that encode text")
    parser.add_argument("--output", type=Path, required=True, help="directory for train.bin and val.bin")
    args = parser.parse_args()

    if args.workers <= 0:
        fail("--workers must be positive")
    if not args.tokenizer.is_file():
        fail(f"{args.tokenizer} is not a file")
    load_tokenizer(args.tokenizer)
    if BOS not in tokenizer.special_tokens:
        fail(f"{args.tokenizer} has no {BOS} token")
    if len(tokenizer.tokens) > MAX_VOCAB:
        fail(f"vocabulary of {len(tokenizer.tokens)} does not fit in {MAX_VOCAB} ids")
    files = sorted(args.input.rglob("*.parquet"))
    val_file = args.input / args.val_file
    if val_file not in files:
        fail(f"{val_file} is not a parquet file under {args.input}")
    splits = {"train": [file for file in files if file != val_file], "val": [val_file]}
    if not splits["train"]:
        fail(f"{args.input} has no files left for training")
    for file in files:
        if "text" not in pq.read_schema(file).names:
            fail(f"{file} has no text column")

    args.output.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers, load_tokenizer, (args.tokenizer,)) as pool:
        for split, split_files in splits.items():
            tasks = [
                (file, group)
                for file in split_files
                for group in range(pq.ParquetFile(file).num_row_groups)
            ]
            path = args.output / f"{split}.bin"
            with open(path, "wb") as out:
                for data in pool.imap(encode_group, tasks):
                    out.write(data)
            print(f"{path}: {path.stat().st_size // array(ID_TYPE).itemsize} tokens", file=sys.stderr)


if __name__ == "__main__":
    main()
