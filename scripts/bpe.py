"""Byte-pair encoding: learn merges from text, then encode and decode with them."""

import heapq
import json
from collections import Counter, defaultdict

import regex

# GPT-4's split pattern, with numbers cut into pieces of at most 2 digits.
SPLIT = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
PATTERN = regex.compile(SPLIT)
# Every token starts as one of the 256 possible byte values.
NUM_BYTES = 256
# Number of pieces whose encoding a tokenizer remembers before it starts over.
CACHE_SIZE = 2**18


def count_pieces(texts):
    """Split texts into pieces and count how often each piece occurs."""
    return Counter(piece for text in texts for piece in PATTERN.findall(text))


def merge(ids, pair, new_id):
    """Replace every occurrence of pair in ids with new_id."""
    merged = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


def learn_merges(piece_counts, num_merges):
    """Return the pairs of token ids to merge, in the order they were learned."""
    words = [list(piece.encode()) for piece in piece_counts]
    weights = list(piece_counts.values())
    # counts[pair] is how often the pair occurs; where[pair] is which words contain it.
    counts = Counter()
    where = defaultdict(set)
    for index, word in enumerate(words):
        for pair in zip(word, word[1:]):
            counts[pair] += weights[index]
            where[pair].add(index)
    heap = [(-count, pair) for pair, count in counts.items()]
    heapq.heapify(heap)

    merges = []
    while len(merges) < num_merges:
        if not heap:
            raise ValueError(f"only {len(merges)} merges possible, need {num_merges}: use more text")
        negative_count, pair = heapq.heappop(heap)
        # Skip heap entries whose count has changed since they were pushed.
        if counts[pair] != -negative_count:
            continue
        new_id = NUM_BYTES + len(merges)
        merges.append(pair)
        changes = Counter()
        for index in where.pop(pair):
            old = words[index]
            new = words[index] = merge(old, pair, new_id)
            for old_pair in zip(old, old[1:]):
                changes[old_pair] -= weights[index]
            for new_pair in zip(new, new[1:]):
                changes[new_pair] += weights[index]
                where[new_pair].add(index)
        for changed, change in changes.items():
            counts[changed] += change
            if change and counts[changed] > 0:
                heapq.heappush(heap, (-counts[changed], changed))
    return merges


class Tokenizer:
    def __init__(self, path):
        with open(path) as file:
            data = json.load(file)
        self.pattern = regex.compile(data["pattern"])
        self.merges = {tuple(pair): NUM_BYTES + rank for rank, pair in enumerate(data["merges"])}
        self.tokens = [bytes([byte]) for byte in range(NUM_BYTES)]
        for left, right in data["merges"]:
            self.tokens.append(self.tokens[left] + self.tokens[right])
        # Special tokens take the ids after the learned ones.
        self.special_tokens = {token: len(self.tokens) + i for i, token in enumerate(data["special_tokens"])}
        self.tokens += [token.encode() for token in data["special_tokens"]]
        self.cache = {}

    def encode_piece(self, ids):
        """Apply the learned merges to one piece, earliest-learned merge first."""
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda pair: self.merges.get(pair, len(self.tokens)))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text):
        """Turn text into token ids; special tokens are never produced from text."""
        ids = []
        for piece in self.pattern.findall(text):
            if piece not in self.cache:
                if len(self.cache) >= CACHE_SIZE:
                    self.cache.clear()
                self.cache[piece] = self.encode_piece(list(piece.encode()))
            ids += self.cache[piece]
        return ids

    def decode(self, ids):
        """Turn token ids back into text."""
        return b"".join(self.tokens[i] for i in ids).decode(errors="replace")
