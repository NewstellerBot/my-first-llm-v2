"""Prepare packed, masked-loss SFT token and mask binaries from selected datasets."""

import argparse
from array import array
import json
import math
from multiprocessing import Pool
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import pyarrow.parquet as pq

from bpe import Tokenizer
from hard_math_env import generate_hard_math_problems

# Output binary dtypes, packing limits, and JSON formatting.
TOKEN_ARRAY_CODE = "H"
TOKEN_DTYPE = np.uint16
MASK_DTYPE = np.uint8
MAX_VOCAB = 2**16
MASK_IGNORE = 0
MASK_TRAIN = 1
JSON_INDENT = 2
TRAIN_TOKENS_FILE = "train_tokens.bin"
TRAIN_MASK_FILE = "train_mask.bin"
VAL_TOKENS_FILE = "val_tokens.bin"
VAL_MASK_FILE = "val_mask.bin"
STATS_FILE = "stats.json"
OPENCODE_EVAL_FILE = "opencode_eval.jsonl"
VERIFY_CHUNK_TOKENS = 16 * 1024 * 1024

# Special token names required in tokenizer.json.
BOS_TOKEN = "<|bos|>"
SYSTEM_START_TOKEN = "<|system_start|>"
SYSTEM_END_TOKEN = "<|system_end|>"
USER_START_TOKEN = "<|user_start|>"
USER_END_TOKEN = "<|user_end|>"
ASSISTANT_START_TOKEN = "<|assistant_start|>"
ASSISTANT_END_TOKEN = "<|assistant_end|>"
PYTHON_START_TOKEN = "<|python_start|>"
PYTHON_END_TOKEN = "<|python_end|>"
OUTPUT_START_TOKEN = "<|output_start|>"
OUTPUT_END_TOKEN = "<|output_end|>"
THINK_START_TOKEN = "<|think_start|>"
THINK_END_TOKEN = "<|think_end|>"
REQUIRED_SPECIAL_TOKENS = (
    BOS_TOKEN,
    SYSTEM_START_TOKEN,
    SYSTEM_END_TOKEN,
    USER_START_TOKEN,
    USER_END_TOKEN,
    ASSISTANT_START_TOKEN,
    ASSISTANT_END_TOKEN,
    PYTHON_START_TOKEN,
    PYTHON_END_TOKEN,
    OUTPUT_START_TOKEN,
    OUTPUT_END_TOKEN,
    THINK_START_TOKEN,
    THINK_END_TOKEN,
)

# Intermediate conversation roles and assistant segment kinds.
ROLE_SYSTEM = "system"
ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
SEG_THINK = "think"
SEG_TEXT = "text"
SEG_PYTHON = "python"
SEG_OUTPUT = "output"

# Supported dataset source names and categories.
SRC_SMOLTALK = "smoltalk"
SRC_GSM8K = "gsm8k"
SRC_ARC = "arc"
SRC_CODEACT = "codeact"
SRC_OPENCODE = "opencode"
SRC_OPENTRACES_RUNTIME = "opentraces_runtime"
SRC_OPENTRACES_HERMES = "opentraces_hermes"
SRC_OPENTHOUGHTS = "openthoughts"
SRC_PYMATH = "pymath"
SRC_HARDMATH = "hardmath"
SRC_REPLAY = "replay"
VALID_SOURCES = (
    SRC_SMOLTALK,
    SRC_GSM8K,
    SRC_ARC,
    SRC_CODEACT,
    SRC_OPENCODE,
    SRC_OPENTRACES_RUNTIME,
    SRC_OPENTRACES_HERMES,
    SRC_OPENTHOUGHTS,
    SRC_PYMATH,
    SRC_HARDMATH,
    SRC_REPLAY,
)
POSITIVE_COUNT_ONLY_SOURCES = (SRC_PYMATH, SRC_HARDMATH, SRC_REPLAY)
SOURCE_SPEC_SEP = ":"
SOURCE_SPEC_PARTS = 2

# Worker pool and batching constants for fast deterministic tokenization.
MAX_WORKERS = 16
ENCODE_CHUNK_SIZE = 256
WAVE_CHUNKS_MULTIPLIER = 16
CAP_WAVE_OVERSAMPLE = 2
SMOLTALK_RG_BATCH = 8
SOURCE_SEED_STRIDE = 1009

# Dataset relative paths, glob patterns, column names, and split/filter settings.
COL_MESSAGES = "messages"
COL_QUESTION = "question"
COL_ANSWER = "answer"
COL_CHOICES = "choices"
COL_ANSWER_KEY = "answerKey"
COL_CONVERSATIONS = "conversations"
COL_ID = "id"
COL_INPUT = "input"
COL_OUTPUT = "output"
COL_UNIT_TESTS = "unit_tests"
COL_AVG_TEST_SCORE = "average_test_score"
FIELD_ROLE = "role"
FIELD_CONTENT = "content"
FIELD_FROM = "from"
FIELD_VALUE = "value"
FIELD_LABEL = "label"
FIELD_TEXT = "text"
FIELD_STEPS = "steps"
FIELD_REASONING = "reasoning_content"
FIELD_TOOL_CALLS = "tool_calls"
FIELD_OBSERVATIONS = "observations"
FIELD_TOOL_NAME = "tool_name"
FIELD_TOOL_CALL_ID = "tool_call_id"
FIELD_SOURCE_CALL_ID = "source_call_id"
FIELD_OUTPUT_SUMMARY = "output_summary"
FIELD_ERROR = "error"
FIELD_CODE = "code"
FIELD_COMMAND = "command"
FIELD_EXIT_CODE = "exit_code"
JSON_COMPACT_SEPARATORS = (",", ":")
NEWLINE_STRIP_CHARS = "\r\n"
OBS_PREFIX_STRIP_CHARS = "\r\n "
STATS_FRACTION_DIGITS = 6
STATS_TIME_DIGITS = 2
VAL_SHUFFLE_SEED_OFFSET = 1

SMOLTALK_DIR = Path("smol-smoltalk/data")
SMOLTALK_TRAIN_GLOB = "train-*.parquet"
SMOLTALK_VAL_FILE = "test-00000-of-00001.parquet"
SMOLTALK_VAL_CAP = 2000

GSM8K_DIR = Path("gsm8k/main")
GSM8K_TRAIN_GLOB = "train-*.parquet"
GSM8K_VAL_GLOB = "test-*.parquet"
GSM8K_CALC_PATTERN = re.compile(r"<<([^<>]+)>>")
GSM8K_EQ_SEP = "="

ARC_SUBDIRS = (Path("arc/ARC-Easy"), Path("arc/ARC-Challenge"))
ARC_TRAIN_GLOB = "train-*.parquet"
ARC_VAL_GLOB = "validation-*.parquet"
ARC_INSTRUCTION = "Answer with the letter only."

CODEACT_DIR = Path("code-act/data")
CODEACT_GLOB = "codeact-*.parquet"
CODEACT_EXEC_OPEN = "<execute>"
CODEACT_EXEC_CLOSE = "</execute>"
CODEACT_EXEC_PATTERN = re.compile(r"<execute>(.*?)</execute>", re.DOTALL)
CODEACT_OBS_PREFIX = "Observation:"

OPENCODE_DIR = Path("opencodeinstruct/data")
OPENCODE_GLOB = "train-*.parquet"
OPENCODE_COLUMNS = (COL_ID, COL_INPUT, COL_OUTPUT, COL_UNIT_TESTS, COL_AVG_TEST_SCORE)
OPENCODE_PASS_SCORE = "1.0"
OPENCODE_VAL_COUNT = 2000
OPENCODE_EVAL_COUNT = 200

OPENTRACES_RUNTIME_DIR = Path("opentraces-runtime/data")
OPENTRACES_HERMES_DIR = Path("opentraces-hermes/data")
OPENTRACES_GLOB = "*.jsonl"
OPENTRACES_ROLE_USER = "user"
OPENTRACES_ROLE_AGENT = "agent"
OPENTRACES_WORKSPACE_PREFIX = "You are operating inside an isolated disposable workspace"
OPENTRACES_TASK_MARKER = "\n\nTask:\n"
OPENTRACES_CODE_TOOLS = frozenset(("bash", "python", "execute", "execute_code"))
OPENTRACES_HERMES_BAD_SUBSTR = "Session database not available"
OPENTRACES_ERR_MARKERS = ('"success": false', '"status": "error"', OPENTRACES_HERMES_BAD_SUBSTR)
MAX_TOOL_NAME_LEN = 64
MAX_OBS_CHARS = 1500
OBS_TRUNC_SUFFIX = "...[truncated]"

OPENTHOUGHTS_DIR = Path("openthoughts-114k/data")
OPENTHOUGHTS_GLOB = "train-*.parquet"
OPENTHOUGHTS_THOUGHT_START = "<|begin_of_thought|>"
OPENTHOUGHTS_THOUGHT_END = "<|end_of_thought|>"
OPENTHOUGHTS_SOL_START = "<|begin_of_solution|>"
OPENTHOUGHTS_SOL_END = "<|end_of_solution|>"
OPENTHOUGHTS_USER_ROLE = "user"
OPENTHOUGHTS_ASST_ROLE = "assistant"

HOLDOUT_VAL_FRAC = 0.05
MIN_HOLDOUT_VAL = 1

# Procedural pymath and hardmath generator constants (non-overlapping with eval seeds 99999 and 88888).
PYMATH_EVAL_SEED = 99999
HARDMATH_EVAL_SEED = 88888
PYMATH_SEED_SALT = 7331
HARDMATH_SEED_SALT = 19193
HARDMATH_FLOAT_FMT = ".12g"
PYMATH_VAL_FRAC = 0.10
PYMATH_NUM_LEVELS = 4
PYMATH_MAX_ATTEMPTS_MULTIPLIER = 20
PYMATH_MAX_ABS_VALUE = 1e12
PYMATH_INT_TOL = 1e-9
PYMATH_DEFAULT_DECIMALS = 4
PYMATH_ROUND_DECIMALS_OPTIONS = (2, 4)
PYMATH_PLAIN_PROMPTS = (
    "Calculate: {expr}",
    "Evaluate the following expression using Python: {expr}",
    "What is {expr}?",
    "Compute the value of {expr}.",
    "Find the result of {expr}.",
)
PYMATH_ROUND_PROMPTS = (
    "Compute {expr} and round to {decimals} decimal places.",
    "Calculate {expr}, rounded to {decimals} decimal places.",
    "Evaluate {expr} to {decimals} decimal places.",
)
PYMATH_ROUND_PROMPT_PROB = 0.35
PYMATH_INT_OPS = ("+", "-", "*")
PYMATH_ADD_SUB_OPS = ("+", "-")
PYMATH_LEVEL1_PATTERNS = 3
PYMATH_LEVEL2_PATTERNS = 3
PYMATH_LEVEL3_PATTERNS = 4
PYMATH_LEVEL4_PATTERNS = 4
PYMATH_LEVEL1_SMALL_MIN = 2
PYMATH_LEVEL1_SMALL_MAX = 99
PYMATH_LEVEL1_LARGE_MIN = 10
PYMATH_LEVEL1_LARGE_MAX = 2500
PYMATH_LEVEL2_INT_MIN = 10
PYMATH_LEVEL2_INT_MAX = 999
PYMATH_LEVEL2_DIV_MIN = 2
PYMATH_LEVEL2_DIV_MAX = 89
PYMATH_LEVEL2_FLOAT_MIN = 1.5
PYMATH_LEVEL2_FLOAT_MAX = 250.0
PYMATH_LEVEL2_FLOAT_DIGITS = 2
PYMATH_LEVEL2_SCALE_MIN = 0.5
PYMATH_LEVEL2_SCALE_MAX = 9.5
PYMATH_LEVEL2_SCALE_DIGITS = 1
PYMATH_LEVEL2_OFFSET_MIN = 1
PYMATH_LEVEL2_OFFSET_MAX = 50
PYMATH_LEVEL2_DENOM_MIN = 2
PYMATH_LEVEL2_DENOM_MAX = 30
PYMATH_LEVEL2_BIAS_MIN = 0.5
PYMATH_LEVEL2_BIAS_MAX = 5.5
PYMATH_SQRT_MIN = 2
PYMATH_SQRT_MAX = 200
PYMATH_LOG_MIN = 2
PYMATH_LOG_MAX = 500
PYMATH_EXP_MIN = 0.2
PYMATH_EXP_MAX = 6.0
PYMATH_EXP_DIGITS = 2
PYMATH_TRIG_ANGLE_MIN = 0.1
PYMATH_TRIG_ANGLE_MAX = 6.0
PYMATH_TRIG_DIGITS = 2
PYMATH_POW_BASE_MIN = 2
PYMATH_POW_BASE_MAX = 15
PYMATH_POW_EXP_MIN = 2
PYMATH_POW_EXP_MAX = 5
PYMATH_COEFF_MIN = 2
PYMATH_COEFF_MAX = 250
PYMATH_SMALL_TERM_MIN = 1
PYMATH_SMALL_TERM_MAX = 50
PYMATH_MID_TERM_MIN = 1
PYMATH_MID_TERM_MAX = 25
PYMATH_PI_MULT_MIN = 2
PYMATH_PI_MULT_MAX = 12
PYMATH_DENOM_SHIFT_MIN = 1
PYMATH_DENOM_SHIFT_MAX = 15
PYMATH_SQUARE_BASE_MIN = 2
PYMATH_SQUARE_BASE_MAX = 9
PYMATH_COS_SHIFT_MIN = 2
PYMATH_COS_SHIFT_MAX = 8
PYMATH_RADICAND_MIN = 1
PYMATH_RADICAND_MAX = 40
PYMATH_TERM_NUM_MIN = 2
PYMATH_TERM_NUM_MAX = 30
PYMATH_TRIG_SCALE_MIN = 3
PYMATH_TRIG_SCALE_MAX = 40
PYMATH_SAFE_GLOBALS = {"__builtins__": {}}
PYMATH_SAFE_LOCALS = {"math": math}

# Pretraining replay stream constants (starting past 16K pretraining runs).
REPLAY_START_OFFSET = 200_000_000
REPLAY_VAL_FRAC = 0.05

# Per-worker tokenizer and special-token cache initialized by Pool initializer.
worker_tokenizer = None
worker_specials = None


def fail(message):
    """Print an error message and exit with non-zero status."""
    sys.exit(f"error: {message}")


def init_worker(tokenizer_path):
    """Load the tokenizer and special token ids once per worker process."""
    global worker_tokenizer, worker_specials
    worker_tokenizer = Tokenizer(tokenizer_path)
    worker_specials = {name: worker_tokenizer.special_tokens[name] for name in REQUIRED_SPECIAL_TOKENS}


def encode_conversation(turns, max_conv_tokens):
    """Encode intermediate conversation turns into token bytes, mask bytes, and token counts."""
    if not turns:
        return None
    sp = worker_specials
    tok = worker_tokenizer
    tokens = [sp[BOS_TOKEN]]
    mask = [MASK_IGNORE]
    asst_trainable = 0

    for role, payload in turns:
        if role == ROLE_SYSTEM:
            if not payload:
                continue
            part = [sp[SYSTEM_START_TOKEN], *tok.encode(payload), sp[SYSTEM_END_TOKEN]]
            tokens.extend(part)
            mask.extend([MASK_IGNORE] * len(part))
        elif role == ROLE_USER:
            part = [sp[USER_START_TOKEN], *tok.encode(payload), sp[USER_END_TOKEN]]
            tokens.extend(part)
            mask.extend([MASK_IGNORE] * len(part))
        elif role == ROLE_ASSISTANT:
            tokens.append(sp[ASSISTANT_START_TOKEN])
            mask.append(MASK_IGNORE)
            turn_trainable = 0
            prev_was_output = False
            for seg_kind, seg_text in payload:
                if seg_kind == SEG_THINK:
                    if not seg_text:
                        continue
                    part = [sp[THINK_START_TOKEN], *tok.encode(seg_text), sp[THINK_END_TOKEN]]
                    tokens.extend(part)
                    mask.extend([MASK_TRAIN] * len(part))
                    turn_trainable += len(part)
                    prev_was_output = False
                elif seg_kind == SEG_TEXT:
                    if not seg_text:
                        continue
                    part = tok.encode(seg_text)
                    if not part:
                        continue
                    tokens.extend(part)
                    mask.extend([MASK_TRAIN] * len(part))
                    turn_trainable += len(part)
                    prev_was_output = False
                elif seg_kind == SEG_PYTHON:
                    if not seg_text:
                        continue
                    part = [sp[PYTHON_START_TOKEN], *tok.encode(seg_text), sp[PYTHON_END_TOKEN]]
                    tokens.extend(part)
                    mask.extend([MASK_TRAIN] * len(part))
                    turn_trainable += len(part)
                    prev_was_output = False
                elif seg_kind == SEG_OUTPUT:
                    if turn_trainable == 0 or prev_was_output:
                        return None
                    part = [sp[OUTPUT_START_TOKEN], *tok.encode(seg_text), sp[OUTPUT_END_TOKEN]]
                    tokens.extend(part)
                    mask.extend([MASK_IGNORE] * len(part))
                    prev_was_output = True
                else:
                    raise ValueError(f"unknown segment kind: {seg_kind}")
            if turn_trainable == 0:
                return None
            tokens.append(sp[ASSISTANT_END_TOKEN])
            mask.append(MASK_TRAIN)
            asst_trainable += turn_trainable + 1
        else:
            raise ValueError(f"unknown role: {role}")
        if len(tokens) > max_conv_tokens:
            return False

    if asst_trainable == 0:
        return None
    if len(tokens) > max_conv_tokens:
        return False
    return array(TOKEN_ARRAY_CODE, tokens).tobytes(), bytes(mask), len(tokens), asst_trainable


def encode_chunk(task):
    """Encode a batch of intermediate conversations in a worker process."""
    conversations, max_conv_tokens = task
    return [encode_conversation(turns, max_conv_tokens) for turns in conversations]


def encode_candidates(pool, candidates, max_conv_tokens, cap):
    """Encode candidate conversations in parallel until cap kept items are collected or exhausted."""
    kept = []
    dropped_too_long = 0
    dropped_invalid = 0
    if not candidates:
        return kept, dropped_too_long, dropped_invalid

    tasks = (
        (candidates[i : i + ENCODE_CHUNK_SIZE], max_conv_tokens)
        for i in range(0, len(candidates), ENCODE_CHUNK_SIZE)
    )
    for results in pool.imap(encode_chunk, tasks):
        for item in results:
            if item is False:
                dropped_too_long += 1
            elif item is None:
                dropped_invalid += 1
            else:
                kept.append(item)
                if cap > 0 and len(kept) >= cap:
                    return kept, dropped_too_long, dropped_invalid
    return kept, dropped_too_long, dropped_invalid


def process_rows(pool, rows, converter, max_conv_tokens, cap):
    """Convert raw rows in waves and encode in parallel until cap kept records are collected."""
    kept = []
    dropped_too_long = 0
    dropped_invalid = 0
    max_wave = ENCODE_CHUNK_SIZE * WAVE_CHUNKS_MULTIPLIER
    pos = 0
    while pos < len(rows):
        remaining = cap - len(kept) if cap > 0 else 0
        wave_size = min(max_wave, max(ENCODE_CHUNK_SIZE, remaining * CAP_WAVE_OVERSAMPLE)) if cap > 0 else max_wave
        wave = rows[pos : pos + wave_size]
        pos += len(wave)
        candidates = []
        for row in wave:
            conv = converter(row)
            if conv is None:
                dropped_invalid += 1
            else:
                candidates.append(conv)
        wave_kept, wave_long, wave_inv = encode_candidates(pool, candidates, max_conv_tokens, remaining)
        kept.extend(wave_kept)
        dropped_too_long += wave_long
        dropped_invalid += wave_inv
        if cap > 0 and len(kept) >= cap:
            break
    return kept, dropped_too_long, dropped_invalid


def split_holdout(items, val_frac):
    """Hold out the last fraction of items for validation without shuffling."""
    val_count = max(MIN_HOLDOUT_VAL, int(len(items) * val_frac))
    if val_count >= len(items):
        return [], items
    return items[:-val_count], items[-val_count:]


def convert_smoltalk_row(messages):
    """Convert a smol-smoltalk messages list into normalized conversation turns."""
    if not messages:
        return None
    turns = []
    for msg in messages:
        role = msg.get(FIELD_ROLE)
        content = msg.get(FIELD_CONTENT)
        if not isinstance(content, str):
            return None
        if role == ROLE_SYSTEM:
            if content.strip():
                turns.append((ROLE_SYSTEM, content))
        elif role == ROLE_USER:
            turns.append((ROLE_USER, content))
        elif role == ROLE_ASSISTANT:
            if not content.strip():
                return None
            turns.append((ROLE_ASSISTANT, [(SEG_TEXT, content)]))
        else:
            return None
    while turns and turns[-1][0] != ROLE_ASSISTANT:
        turns.pop()
    if not any(role == ROLE_USER for role, _ in turns) or not any(role == ROLE_ASSISTANT for role, _ in turns):
        return None
    return turns


def convert_gsm8k_row(question, answer):
    """Convert a GSM8K row, rewriting <<expr=val>> into python and output segments."""
    if not question or not answer:
        return None
    segments = []
    pos = 0
    for match in GSM8K_CALC_PATTERN.finditer(answer):
        if match.start() > pos:
            segments.append((SEG_TEXT, answer[pos : match.start()]))
        inner = match.group(1)
        if GSM8K_EQ_SEP in inner:
            expr, val = inner.rsplit(GSM8K_EQ_SEP, 1)
            expr = expr.strip()
            val = val.strip()
            if expr:
                segments.append((SEG_PYTHON, expr))
                segments.append((SEG_OUTPUT, val))
            else:
                segments.append((SEG_TEXT, match.group(0)))
        else:
            segments.append((SEG_TEXT, match.group(0)))
        pos = match.end()
    if pos < len(answer):
        segments.append((SEG_TEXT, answer[pos:]))
    if not segments:
        return None
    return [(ROLE_USER, question.strip()), (ROLE_ASSISTANT, segments)]


def convert_arc_row(question, choices, answer_key):
    """Convert an ARC multiple-choice row into a letter-only prompt and answer."""
    if not question or not choices or not answer_key:
        return None
    labels = choices.get(FIELD_LABEL) or []
    texts = choices.get(FIELD_TEXT) or []
    if len(labels) != len(texts) or not labels:
        return None
    lines = [question.strip()]
    for label, text in zip(labels, texts):
        lines.append(f"{label}. {text}")
    lines.append(ARC_INSTRUCTION)
    return [(ROLE_USER, "\n".join(lines)), (ROLE_ASSISTANT, [(SEG_TEXT, str(answer_key).strip())])]


def parse_codeact_assistant(content):
    """Split a CodeAct assistant message into text and python segments."""
    if content.count(CODEACT_EXEC_OPEN) != content.count(CODEACT_EXEC_CLOSE):
        return None
    segments = []
    pos = 0
    for match in CODEACT_EXEC_PATTERN.finditer(content):
        if match.start() > pos:
            segments.append((SEG_TEXT, content[pos : match.start()]))
        code = match.group(1).strip(NEWLINE_STRIP_CHARS)
        if code:
            segments.append((SEG_PYTHON, code))
        pos = match.end()
    if pos < len(content):
        segments.append((SEG_TEXT, content[pos:]))
    return segments


def convert_codeact_row(messages):
    """Convert a CodeAct conversation, merging Observation user turns into assistant tool outputs."""
    if not messages:
        return None
    turns = []
    active_asst = None
    for msg in messages:
        role = msg.get(FIELD_ROLE)
        content = msg.get(FIELD_CONTENT)
        if not isinstance(content, str):
            return None
        if role == ROLE_SYSTEM:
            if active_asst is not None:
                turns.append((ROLE_ASSISTANT, active_asst))
                active_asst = None
            if content.strip():
                turns.append((ROLE_SYSTEM, content))
        elif role == ROLE_USER:
            if active_asst is not None and content.startswith(CODEACT_OBS_PREFIX):
                obs_text = content[len(CODEACT_OBS_PREFIX) :].lstrip(OBS_PREFIX_STRIP_CHARS)
                active_asst.append((SEG_OUTPUT, obs_text))
            else:
                if active_asst is not None:
                    turns.append((ROLE_ASSISTANT, active_asst))
                    active_asst = None
                turns.append((ROLE_USER, content))
        elif role == ROLE_ASSISTANT:
            if not content.strip():
                return None
            segs = parse_codeact_assistant(content)
            if not segs:
                return None
            if active_asst is None:
                active_asst = list(segs)
            else:
                active_asst.extend(segs)
        else:
            return None
    if active_asst is not None:
        turns.append((ROLE_ASSISTANT, active_asst))
    if not turns or turns[-1][0] != ROLE_ASSISTANT:
        return None
    if not turns[-1][1] or turns[-1][1][-1][0] == SEG_OUTPUT:
        return None
    return turns


def convert_opencode_row(prompt, response):
    """Convert a passing OpenCodeInstruct row into a single-turn coding conversation."""
    if not isinstance(prompt, str) or not isinstance(response, str):
        return None
    prompt = prompt.strip()
    response = response.strip()
    if not prompt or not response:
        return None
    return [(ROLE_USER, prompt), (ROLE_ASSISTANT, [(SEG_TEXT, response)])]


def extract_opentraces_obs(ob):
    """Extract readable, bounded observation text and success flag from an OpenTraces observation."""
    raw = ob.get(FIELD_CONTENT)
    if raw is None:
        raw = ob.get(FIELD_OUTPUT_SUMMARY)
    raw_str = "" if raw is None else str(raw)
    err = ob.get(FIELD_ERROR)
    has_bad_marker = any(marker in raw_str for marker in OPENTRACES_ERR_MARKERS)
    obs_text = raw_str
    parsed_err = None
    if raw_str.startswith("{"):
        try:
            parsed = json.loads(raw_str)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get(COL_OUTPUT), str):
            obs_text = parsed[COL_OUTPUT]
            parsed_err = parsed.get(FIELD_ERROR)
            exit_code = parsed.get(FIELD_EXIT_CODE)
            if isinstance(exit_code, int) and exit_code != 0:
                obs_text = f"{obs_text}\n[exit_code={exit_code}]".strip()
    is_ok = (not err) and (not parsed_err) and (not has_bad_marker)
    full_err = err or parsed_err
    if full_err and str(full_err) not in obs_text:
        obs_text = f"{obs_text}\nError: {full_err}".strip()
    if len(obs_text) > MAX_OBS_CHARS:
        obs_text = obs_text[:MAX_OBS_CHARS] + OBS_TRUNC_SUFFIX
    return obs_text, is_ok, raw_str


def strip_workspace_header(text):
    """Strip the disposable workspace rules header from an OpenTraces user prompt when present."""
    if text.startswith(OPENTRACES_WORKSPACE_PREFIX) and OPENTRACES_TASK_MARKER in text:
        return text.split(OPENTRACES_TASK_MARKER, 1)[1].strip()
    return text.strip()


def format_opentraces_tool_call(tool_name, tool_input, needs_leading_newline):
    """Format a single OpenTraces tool call as a python block or structured tool text segment."""
    if tool_name.lower() in OPENTRACES_CODE_TOOLS and isinstance(tool_input, dict):
        if isinstance(tool_input.get(FIELD_CODE), str) and tool_input[FIELD_CODE].strip():
            return SEG_PYTHON, tool_input[FIELD_CODE].strip(NEWLINE_STRIP_CHARS)
        if isinstance(tool_input.get(FIELD_COMMAND), str) and tool_input[FIELD_COMMAND].strip():
            return SEG_PYTHON, tool_input[FIELD_COMMAND].strip(NEWLINE_STRIP_CHARS)
    if isinstance(tool_input, (dict, list)):
        compact_args = json.dumps(tool_input, ensure_ascii=False, separators=JSON_COMPACT_SEPARATORS)
    else:
        compact_args = "" if tool_input is None else str(tool_input)
    prefix = "\n" if needs_leading_newline else ""
    return SEG_TEXT, f"{prefix}[Tool: {tool_name}]\n{compact_args}\n"


def convert_opentraces_trace(trace, filter_hermes):
    """Convert an OpenTraces 0.2.0 trace dict into normalized conversation turns."""
    steps = trace.get(FIELD_STEPS)
    if not isinstance(steps, list) or not steps:
        return None
    turns = []
    active_asst = None
    total_obs = 0
    ok_obs = 0

    for step in steps:
        role = step.get(FIELD_ROLE)
        if role == OPENTRACES_ROLE_USER:
            if active_asst is not None:
                turns.append((ROLE_ASSISTANT, active_asst))
                active_asst = None
            content = strip_workspace_header(str(step.get(FIELD_CONTENT) or ""))
            if not content:
                return None
            turns.append((ROLE_USER, content))
        elif role == OPENTRACES_ROLE_AGENT:
            if active_asst is None:
                active_asst = []
            reasoning = str(step.get(FIELD_REASONING) or "").strip()
            if reasoning:
                active_asst.append((SEG_THINK, reasoning))
            content = str(step.get(FIELD_CONTENT) or "").strip()
            if content:
                active_asst.append((SEG_TEXT, content))
            tool_calls = step.get(FIELD_TOOL_CALLS) or []
            observations = step.get(FIELD_OBSERVATIONS) or []
            obs_by_id = {
                ob.get(FIELD_SOURCE_CALL_ID): ob
                for ob in observations
                if isinstance(ob, dict) and ob.get(FIELD_SOURCE_CALL_ID)
            }
            for idx, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    return None
                tool_name = str(tc.get(FIELD_TOOL_NAME) or "").strip()
                if not tool_name or len(tool_name) > MAX_TOOL_NAME_LEN or "\n" in tool_name:
                    return None
                needs_nl = bool(active_asst) and active_asst[-1][0] == SEG_TEXT
                active_asst.append(format_opentraces_tool_call(tool_name, tc.get(COL_INPUT), needs_nl))
                ob = obs_by_id.get(tc.get(FIELD_TOOL_CALL_ID))
                if ob is None and idx < len(observations) and isinstance(observations[idx], dict):
                    ob = observations[idx]
                if ob is not None:
                    obs_text, is_ok, raw_str = extract_opentraces_obs(ob)
                    if filter_hermes and OPENTRACES_HERMES_BAD_SUBSTR in raw_str:
                        return None
                    total_obs += 1
                    if is_ok:
                        ok_obs += 1
                    active_asst.append((SEG_OUTPUT, obs_text))
        else:
            return None

    if active_asst is not None:
        turns.append((ROLE_ASSISTANT, active_asst))
    if filter_hermes and (total_obs == 0 or ok_obs == 0):
        return None
    if not any(role == ROLE_USER for role, _ in turns) or not any(role == ROLE_ASSISTANT for role, _ in turns):
        return None
    if turns[-1][0] != ROLE_ASSISTANT or not turns[-1][1] or turns[-1][1][-1][0] == SEG_OUTPUT:
        return None
    return turns


def convert_openthoughts_row(conversations):
    """Convert an OpenThoughts row into user prompt plus think and solution segments."""
    if not conversations or len(conversations) < SOURCE_SPEC_PARTS:
        return None
    user_msg, asst_msg = conversations[0], conversations[1]
    if user_msg.get(FIELD_FROM) != OPENTHOUGHTS_USER_ROLE or asst_msg.get(FIELD_FROM) != OPENTHOUGHTS_ASST_ROLE:
        return None
    user_text = str(user_msg.get(FIELD_VALUE) or "").strip()
    asst_text = str(asst_msg.get(FIELD_VALUE) or "")
    t_start = asst_text.find(OPENTHOUGHTS_THOUGHT_START)
    t_end = asst_text.find(OPENTHOUGHTS_THOUGHT_END)
    s_start = asst_text.find(OPENTHOUGHTS_SOL_START)
    s_end = asst_text.find(OPENTHOUGHTS_SOL_END)
    if min(t_start, t_end, s_start, s_end) < 0 or t_end <= t_start or s_end <= s_start:
        return None
    thought = asst_text[t_start + len(OPENTHOUGHTS_THOUGHT_START) : t_end].strip()
    solution = asst_text[s_start + len(OPENTHOUGHTS_SOL_START) : s_end].strip()
    if not user_text or not thought or not solution:
        return None
    return [(ROLE_USER, user_text), (ROLE_ASSISTANT, [(SEG_THINK, thought), (SEG_TEXT, solution)])]


def make_pymath_level1(rng):
    """Build a level-1 multi-op integer arithmetic expression and its Python form."""
    pattern = rng.randrange(PYMATH_LEVEL1_PATTERNS)
    a = rng.randint(PYMATH_LEVEL1_LARGE_MIN, PYMATH_LEVEL1_LARGE_MAX)
    b = rng.randint(PYMATH_LEVEL1_SMALL_MIN, PYMATH_LEVEL1_SMALL_MAX)
    c = rng.randint(PYMATH_LEVEL1_LARGE_MIN, PYMATH_LEVEL1_LARGE_MAX)
    d = rng.randint(PYMATH_LEVEL1_SMALL_MIN, PYMATH_LEVEL1_SMALL_MAX)
    op1 = rng.choice(PYMATH_INT_OPS)
    op2 = rng.choice(PYMATH_ADD_SUB_OPS)
    op3 = rng.choice(PYMATH_INT_OPS)
    if pattern == 0:
        expr = f"{a} {op1} {b} {op2} {c} {op3} {d}"
    elif pattern == 1:
        expr = f"({a} {op2} {c}) * ({b} {rng.choice(PYMATH_ADD_SUB_OPS)} {d})"
    else:
        e = rng.randint(PYMATH_LEVEL1_SMALL_MIN, PYMATH_LEVEL1_SMALL_MAX)
        expr = f"{a} {op2} {b} * ({c} {rng.choice(PYMATH_ADD_SUB_OPS)} {d}) + {e}"
    return expr, expr


def make_pymath_level2(rng):
    """Build a level-2 float and division arithmetic expression and its Python form."""
    pattern = rng.randrange(PYMATH_LEVEL2_PATTERNS)
    a = rng.randint(PYMATH_LEVEL2_INT_MIN, PYMATH_LEVEL2_INT_MAX)
    b = rng.randint(PYMATH_LEVEL2_DIV_MIN, PYMATH_LEVEL2_DIV_MAX)
    c = round(rng.uniform(PYMATH_LEVEL2_FLOAT_MIN, PYMATH_LEVEL2_FLOAT_MAX), PYMATH_LEVEL2_FLOAT_DIGITS)
    d = rng.randint(PYMATH_LEVEL2_DIV_MIN, PYMATH_LEVEL2_DIV_MAX)
    op1 = rng.choice(PYMATH_ADD_SUB_OPS)
    op2 = rng.choice(PYMATH_ADD_SUB_OPS)
    if pattern == 0:
        div2 = rng.randint(PYMATH_LEVEL2_DIV_MIN, PYMATH_LEVEL2_DIV_MAX)
        expr = f"{a} / {b} {op1} {c} {op2} {d} / {div2}"
    elif pattern == 1:
        e = round(rng.uniform(PYMATH_LEVEL2_FLOAT_MIN, PYMATH_LEVEL2_FLOAT_MAX), PYMATH_LEVEL2_FLOAT_DIGITS)
        scale = round(rng.uniform(PYMATH_LEVEL2_SCALE_MIN, PYMATH_LEVEL2_SCALE_MAX), PYMATH_LEVEL2_SCALE_DIGITS)
        expr = f"({c} {op1} {e}) / {b} {op2} {a} * {scale}"
    else:
        off = rng.randint(PYMATH_LEVEL2_OFFSET_MIN, PYMATH_LEVEL2_OFFSET_MAX)
        den = rng.randint(PYMATH_LEVEL2_DENOM_MIN, PYMATH_LEVEL2_DENOM_MAX)
        bias = round(rng.uniform(PYMATH_LEVEL2_BIAS_MIN, PYMATH_LEVEL2_BIAS_MAX), PYMATH_LEVEL2_SCALE_DIGITS)
        expr = f"{a} / {b} {op1} {off} - {d} / ({den} + {bias})"
    return expr, expr


def make_pymath_level3(rng):
    """Build a level-3 expression using powers, sqrt, log, exp, pi, and e."""
    pattern = rng.randrange(PYMATH_LEVEL3_PATTERNS)
    a = rng.randint(PYMATH_COEFF_MIN, PYMATH_COEFF_MAX)
    b = rng.randint(PYMATH_LEVEL2_DIV_MIN, PYMATH_LEVEL2_DIV_MAX)
    s = rng.randint(PYMATH_SQRT_MIN, PYMATH_SQRT_MAX)
    base = rng.randint(PYMATH_POW_BASE_MIN, PYMATH_POW_BASE_MAX)
    pw = rng.randint(PYMATH_POW_EXP_MIN, PYMATH_POW_EXP_MAX)
    op1 = rng.choice(PYMATH_ADD_SUB_OPS)
    op2 = rng.choice(PYMATH_ADD_SUB_OPS)
    if pattern == 0:
        c = rng.randint(PYMATH_SMALL_TERM_MIN, PYMATH_SMALL_TERM_MAX)
        d = rng.randint(PYMATH_MID_TERM_MIN, PYMATH_MID_TERM_MAX)
        user_expr = f"{a} / {b} {op1} {c} {op2} {d}/sqrt({s})"
        py_expr = f"{a} / {b} {op1} {c} {op2} {d} / math.sqrt({s})"
    elif pattern == 1:
        lg = rng.randint(PYMATH_LOG_MIN, PYMATH_LOG_MAX)
        user_expr = f"{base}^{pw} {op1} sqrt({s}) {op2} log({lg})"
        py_expr = f"{base}**{pw} {op1} math.sqrt({s}) {op2} math.log({lg})"
    elif pattern == 2:
        ex = round(rng.uniform(PYMATH_EXP_MIN, PYMATH_EXP_MAX), PYMATH_EXP_DIGITS)
        pm = rng.randint(PYMATH_PI_MULT_MIN, PYMATH_PI_MULT_MAX)
        user_expr = f"exp({ex}) {op1} {a} / {b} {op2} {pm} * pi"
        py_expr = f"math.exp({ex}) {op1} {a} / {b} {op2} {pm} * math.pi"
    else:
        shift = rng.randint(PYMATH_DENOM_SHIFT_MIN, PYMATH_DENOM_SHIFT_MAX)
        user_expr = f"({a} * e {op1} sqrt({s})) / ({b} {op2} {shift})"
        py_expr = f"({a} * math.e {op1} math.sqrt({s})) / ({b} {op2} {shift})"
    return user_expr, py_expr


def make_pymath_level4(rng):
    """Build a level-4 nested compound expression mixing trig, log, exp, sqrt, powers, and constants."""
    pattern = rng.randrange(PYMATH_LEVEL4_PATTERNS)
    a = rng.randint(PYMATH_COEFF_MIN, PYMATH_COEFF_MAX)
    b = rng.randint(PYMATH_LEVEL2_DIV_MIN, PYMATH_LEVEL2_DIV_MAX)
    s = rng.randint(PYMATH_SQRT_MIN, PYMATH_SQRT_MAX)
    lg = rng.randint(PYMATH_LOG_MIN, PYMATH_LOG_MAX)
    ang = round(rng.uniform(PYMATH_TRIG_ANGLE_MIN, PYMATH_TRIG_ANGLE_MAX), PYMATH_TRIG_DIGITS)
    ex = round(rng.uniform(PYMATH_EXP_MIN, PYMATH_EXP_MAX), PYMATH_EXP_DIGITS)
    op1 = rng.choice(PYMATH_ADD_SUB_OPS)
    op2 = rng.choice(PYMATH_ADD_SUB_OPS)
    if pattern == 0:
        k = rng.randint(PYMATH_PI_MULT_MIN, PYMATH_PI_MULT_MAX)
        sq = rng.randint(PYMATH_SQUARE_BASE_MIN, PYMATH_SQUARE_BASE_MAX)
        user_expr = f"sin(pi / {k}) * {a} {op1} log({lg}) {op2} {sq}^2"
        py_expr = f"math.sin(math.pi / {k}) * {a} {op1} math.log({lg}) {op2} {sq}**2"
    elif pattern == 1:
        cs = rng.randint(PYMATH_COS_SHIFT_MIN, PYMATH_COS_SHIFT_MAX)
        user_expr = f"(exp({ex}) + sqrt({s})) / (cos({ang}) + {cs})"
        py_expr = f"(math.exp({ex}) + math.sqrt({s})) / (math.cos({ang}) + {cs})"
    elif pattern == 2:
        c = rng.randint(PYMATH_RADICAND_MIN, PYMATH_RADICAND_MAX)
        d = rng.randint(PYMATH_TERM_NUM_MIN, PYMATH_TERM_NUM_MAX)
        sq = rng.randint(PYMATH_SQUARE_BASE_MIN, PYMATH_SQUARE_BASE_MAX)
        user_expr = f"{a} * pi / {b} {op1} sqrt({c} + {sq}^2) {op2} {d} / sqrt({s})"
        py_expr = f"{a} * math.pi / {b} {op1} math.sqrt({c} + {sq}**2) {op2} {d} / math.sqrt({s})"
    else:
        ts = rng.randint(PYMATH_TRIG_SCALE_MIN, PYMATH_TRIG_SCALE_MAX)
        user_expr = f"({a} / {b} {op1} cos({ang}) * {ts}) {op2} log({lg}) / e"
        py_expr = f"({a} / {b} {op1} math.cos({ang}) * {ts}) {op2} math.log({lg}) / math.e"
    return user_expr, py_expr


PYMATH_GENERATORS = (make_pymath_level1, make_pymath_level2, make_pymath_level3, make_pymath_level4)


def format_pymath_value(value, decimals):
    """Format a finite numeric result with optional decimal rounding."""
    if decimals is not None:
        return f"{value:.{decimals}f}"
    if isinstance(value, int) or abs(value - round(value)) < PYMATH_INT_TOL:
        return str(int(round(value)))
    return f"{value:.{PYMATH_DEFAULT_DECIMALS}f}".rstrip("0").rstrip(".")


def generate_pymath_conversations(count, seed):
    """Generate deterministic unique Python-tool arithmetic conversations split 90/10 train/val."""
    rng = random.Random(seed * SOURCE_SEED_STRIDE + PYMATH_SEED_SALT)
    seen = set()
    conversations = []
    max_attempts = count * PYMATH_MAX_ATTEMPTS_MULTIPLIER
    attempts = 0

    while len(conversations) < count and attempts < max_attempts:
        attempts += 1
        level_idx = len(conversations) % PYMATH_NUM_LEVELS
        user_expr, py_expr = PYMATH_GENERATORS[level_idx](rng)
        if py_expr in seen:
            continue
        try:
            value = eval(py_expr, PYMATH_SAFE_GLOBALS, PYMATH_SAFE_LOCALS)
        except (ArithmeticError, ValueError):
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) >= PYMATH_MAX_ABS_VALUE:
            continue
        seen.add(py_expr)
        is_exact_int = isinstance(value, int) or (level_idx == 0 and abs(value - round(value)) < PYMATH_INT_TOL)
        exact_val = str(int(round(value))) if is_exact_int else str(value)
        if not is_exact_int and rng.random() < PYMATH_ROUND_PROMPT_PROB:
            decimals = rng.choice(PYMATH_ROUND_DECIMALS_OPTIONS)
            prompt = rng.choice(PYMATH_ROUND_PROMPTS).format(expr=user_expr, decimals=decimals)
            formatted_val = format_pymath_value(value, decimals)
        else:
            prompt = rng.choice(PYMATH_PLAIN_PROMPTS).format(expr=user_expr)
            formatted_val = format_pymath_value(value, None)
        segments = [
            (SEG_PYTHON, py_expr),
            (SEG_OUTPUT, exact_val),
            (SEG_TEXT, f"The answer is {formatted_val}.\n#### {formatted_val}"),
        ]
        conversations.append([(ROLE_USER, prompt), (ROLE_ASSISTANT, segments)])

    if len(conversations) < count:
        fail(f"pymath generated only {len(conversations)} unique expressions out of {count}")
    val_count = max(MIN_HOLDOUT_VAL, int(round(count * PYMATH_VAL_FRAC))) if count > 1 else 0
    return conversations[:-val_count] if val_count else conversations, conversations[-val_count:] if val_count else []


def generate_hardmath_conversations(count, seed):
    """Generate deterministic Level 5-7 programmatic Python-tool conversations split 90/10 train/val."""
    gen_seed = seed * SOURCE_SEED_STRIDE + HARDMATH_SEED_SALT
    if gen_seed == HARDMATH_EVAL_SEED:
        fail(f"hardmath generator seed {gen_seed} collides with held-out eval seed {HARDMATH_EVAL_SEED}")
    problems = generate_hard_math_problems(count, gen_seed)
    conversations = []
    for prob in problems:
        ans = prob["answer"]
        is_int = abs(ans - round(ans)) < PYMATH_INT_TOL
        tool_out = str(int(round(ans))) if is_int else format(ans, HARDMATH_FLOAT_FMT)
        segments = [
            (SEG_PYTHON, prob["reference_code"]),
            (SEG_OUTPUT, tool_out),
            (SEG_TEXT, f"The answer is {tool_out}.\n#### {tool_out}"),
        ]
        conversations.append([(ROLE_USER, prob["prompt"]), (ROLE_ASSISTANT, segments)])
    val_count = max(MIN_HOLDOUT_VAL, int(round(count * PYMATH_VAL_FRAC))) if count > 1 else 0
    return conversations[:-val_count] if val_count else conversations, conversations[-val_count:] if val_count else []


def make_split_stats(records, dropped_too_long, dropped_invalid):
    """Build a per-split statistics dictionary from encoded records."""
    return {
        "kept": len(records),
        "dropped_too_long": dropped_too_long,
        "dropped_invalid": dropped_invalid,
        "tokens": sum(rec[2] for rec in records),
        "assistant_tokens": sum(rec[3] for rec in records),
    }


def prepare_smoltalk(pool, sft_dir, cap, max_conv_tokens, seed):
    """Load, convert, and encode smol-smoltalk train (row-group streamed) and capped val splits."""
    data_dir = sft_dir / SMOLTALK_DIR
    train_files = sorted(data_dir.glob(SMOLTALK_TRAIN_GLOB))
    val_file = data_dir / SMOLTALK_VAL_FILE
    rng = random.Random(seed)

    row_groups = [(f, rg) for f in train_files for rg in range(pq.ParquetFile(f).num_row_groups)]
    rng.shuffle(row_groups)
    train_records = []
    train_too_long = 0
    train_invalid = 0
    for start in range(0, len(row_groups), SMOLTALK_RG_BATCH):
        batch_rgs = row_groups[start : start + SMOLTALK_RG_BATCH]
        raw_rows = []
        for f, rg in batch_rgs:
            raw_rows.extend(pq.ParquetFile(f).read_row_group(rg, columns=[COL_MESSAGES]).column(COL_MESSAGES).to_pylist())
        rng.shuffle(raw_rows)
        candidates = []
        for msgs in raw_rows:
            conv = convert_smoltalk_row(msgs)
            if conv is None:
                train_invalid += 1
            else:
                candidates.append(conv)
        remaining = cap - len(train_records) if cap > 0 else 0
        kept, too_long, invalid = encode_candidates(pool, candidates, max_conv_tokens, remaining)
        train_records.extend(kept)
        train_too_long += too_long
        train_invalid += invalid
        if cap > 0 and len(train_records) >= cap:
            break

    val_pf = pq.ParquetFile(val_file)
    val_records = []
    val_too_long = 0
    val_invalid = 0
    for rg in range(val_pf.num_row_groups):
        val_candidates = []
        for msgs in val_pf.read_row_group(rg, columns=[COL_MESSAGES]).column(COL_MESSAGES).to_pylist():
            conv = convert_smoltalk_row(msgs)
            if conv is None:
                val_invalid += 1
            else:
                val_candidates.append(conv)
        remaining = SMOLTALK_VAL_CAP - len(val_records)
        kept, too_long, invalid = encode_candidates(pool, val_candidates, max_conv_tokens, remaining)
        val_records.extend(kept)
        val_too_long += too_long
        val_invalid += invalid
        if len(val_records) >= SMOLTALK_VAL_CAP:
            break
    return train_records, val_records, make_split_stats(train_records, train_too_long, train_invalid), make_split_stats(val_records, val_too_long, val_invalid)


def prepare_gsm8k(pool, sft_dir, cap, max_conv_tokens, seed):
    """Load, convert, and encode GSM8K train and test splits with calculator tags."""
    data_dir = sft_dir / GSM8K_DIR
    cols = [COL_QUESTION, COL_ANSWER]
    train_rows = [r for f in sorted(data_dir.glob(GSM8K_TRAIN_GLOB)) for r in pq.read_table(f, columns=cols).to_pylist()]
    val_rows = [r for f in sorted(data_dir.glob(GSM8K_VAL_GLOB)) for r in pq.read_table(f, columns=cols).to_pylist()]
    random.Random(seed).shuffle(train_rows)

    conv_fn = lambda r: convert_gsm8k_row(r[COL_QUESTION], r[COL_ANSWER])
    train_recs, train_long, train_inv = process_rows(pool, train_rows, conv_fn, max_conv_tokens, cap)
    val_recs, val_long, val_inv = process_rows(pool, val_rows, conv_fn, max_conv_tokens, 0)
    return train_recs, val_recs, make_split_stats(train_recs, train_long, train_inv), make_split_stats(val_recs, val_long, val_inv)


def prepare_arc(pool, sft_dir, cap, max_conv_tokens, seed):
    """Load, convert, and encode ARC-Easy and ARC-Challenge train and validation splits."""
    train_rows, val_rows = [], []
    cols = [COL_QUESTION, COL_CHOICES, COL_ANSWER_KEY]
    for sub in ARC_SUBDIRS:
        for f in sorted((sft_dir / sub).glob(ARC_TRAIN_GLOB)):
            train_rows.extend(pq.read_table(f, columns=cols).to_pylist())
        for f in sorted((sft_dir / sub).glob(ARC_VAL_GLOB)):
            val_rows.extend(pq.read_table(f, columns=cols).to_pylist())
    random.Random(seed).shuffle(train_rows)

    conv_fn = lambda r: convert_arc_row(r[COL_QUESTION], r[COL_CHOICES], r[COL_ANSWER_KEY])
    train_recs, train_long, train_inv = process_rows(pool, train_rows, conv_fn, max_conv_tokens, cap)
    val_recs, val_long, val_inv = process_rows(pool, val_rows, conv_fn, max_conv_tokens, 0)
    return train_recs, val_recs, make_split_stats(train_recs, train_long, train_inv), make_split_stats(val_recs, val_long, val_inv)


def prepare_codeact(pool, sft_dir, cap, max_conv_tokens, seed):
    """Load, convert, and encode CodeAct conversations with a 5% tail validation holdout."""
    files = sorted((sft_dir / CODEACT_DIR).glob(CODEACT_GLOB))
    all_rows = [msgs for f in files for msgs in pq.read_table(f, columns=[COL_CONVERSATIONS]).column(COL_CONVERSATIONS).to_pylist()]
    train_rows, val_rows = split_holdout(all_rows, HOLDOUT_VAL_FRAC)
    random.Random(seed).shuffle(train_rows)

    train_recs, train_long, train_inv = process_rows(pool, train_rows, convert_codeact_row, max_conv_tokens, cap)
    val_recs, val_long, val_inv = process_rows(pool, val_rows, convert_codeact_row, max_conv_tokens, 0)
    return train_recs, val_recs, make_split_stats(train_recs, train_long, train_inv), make_split_stats(val_recs, val_long, val_inv)


def prepare_opencode(pool, sft_dir, output_dir, cap, max_conv_tokens, seed):
    """Filter passing OpenCodeInstruct rows, hold out last 2000 for val, and write 200 eval rows."""
    files = sorted((sft_dir / OPENCODE_DIR).glob(OPENCODE_GLOB))
    passing = []
    for f in files:
        table = pq.read_table(f, columns=list(OPENCODE_COLUMNS))
        ids = table.column(COL_ID).to_pylist()
        inputs = table.column(COL_INPUT).to_pylist()
        outputs = table.column(COL_OUTPUT).to_pylist()
        tests = table.column(COL_UNIT_TESTS).to_pylist()
        scores = table.column(COL_AVG_TEST_SCORE).to_pylist()
        for row_id, inp, out, unit_tests, score in zip(ids, inputs, outputs, tests, scores):
            if str(score) == OPENCODE_PASS_SCORE:
                passing.append((row_id, inp, out, unit_tests))

    if len(passing) <= OPENCODE_VAL_COUNT:
        fail(f"opencode has only {len(passing)} passing rows, need more than {OPENCODE_VAL_COUNT}")
    train_rows = passing[:-OPENCODE_VAL_COUNT]
    val_rows = passing[-OPENCODE_VAL_COUNT:]
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_path = output_dir / OPENCODE_EVAL_FILE
    with open(eval_path, "w") as out_file:
        for row_id, inp, out, unit_tests in val_rows[:OPENCODE_EVAL_COUNT]:
            record = {COL_ID: row_id, COL_INPUT: inp, COL_OUTPUT: out, COL_UNIT_TESTS: unit_tests}
            out_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    random.Random(seed).shuffle(train_rows)
    conv_fn = lambda row: convert_opencode_row(row[1], row[2])
    train_recs, train_long, train_inv = process_rows(pool, train_rows, conv_fn, max_conv_tokens, cap)
    val_recs, val_long, val_inv = process_rows(pool, val_rows, conv_fn, max_conv_tokens, 0)
    return train_recs, val_recs, make_split_stats(train_recs, train_long, train_inv), make_split_stats(val_recs, val_long, val_inv)


def prepare_opentraces(pool, data_dir, filter_hermes, cap, max_conv_tokens, seed):
    """Load, filter, convert, and encode OpenTraces 0.2.0 JSONL traces with a 5% tail val split."""
    files = sorted(data_dir.glob(OPENTRACES_GLOB))
    raw_lines = []
    for f in files:
        with open(f) as fh:
            for line in fh:
                if line.strip():
                    raw_lines.append(line)
    train_lines, val_lines = split_holdout(raw_lines, HOLDOUT_VAL_FRAC)
    random.Random(seed).shuffle(train_lines)

    conv_fn = lambda line: convert_opentraces_trace(json.loads(line), filter_hermes)
    train_recs, train_long, train_inv = process_rows(pool, train_lines, conv_fn, max_conv_tokens, cap)
    val_recs, val_long, val_inv = process_rows(pool, val_lines, conv_fn, max_conv_tokens, 0)
    return train_recs, val_recs, make_split_stats(train_recs, train_long, train_inv), make_split_stats(val_recs, val_long, val_inv)


def prepare_openthoughts(pool, sft_dir, cap, max_conv_tokens, seed):
    """Load, convert, and encode OpenThoughts traces with complete thought and solution blocks."""
    files = sorted((sft_dir / OPENTHOUGHTS_DIR).glob(OPENTHOUGHTS_GLOB))
    all_rows = [convs for f in files for convs in pq.read_table(f, columns=[COL_CONVERSATIONS]).column(COL_CONVERSATIONS).to_pylist()]
    train_rows, val_rows = split_holdout(all_rows, HOLDOUT_VAL_FRAC)
    random.Random(seed).shuffle(train_rows)

    train_recs, train_long, train_inv = process_rows(pool, train_rows, convert_openthoughts_row, max_conv_tokens, cap)
    val_recs, val_long, val_inv = process_rows(pool, val_rows, convert_openthoughts_row, max_conv_tokens, 0)
    return train_recs, val_recs, make_split_stats(train_recs, train_long, train_inv), make_split_stats(val_recs, val_long, val_inv)


def prepare_pymath(pool, count, max_conv_tokens, seed):
    """Generate and encode procedural Python-tool arithmetic conversations."""
    train_cands, val_cands = generate_pymath_conversations(count, seed)
    train_recs, train_long, train_inv = encode_candidates(pool, train_cands, max_conv_tokens, 0)
    val_recs, val_long, val_inv = encode_candidates(pool, val_cands, max_conv_tokens, 0)
    return train_recs, val_recs, make_split_stats(train_recs, train_long, train_inv), make_split_stats(val_recs, val_long, val_inv)


def prepare_hardmath(pool, count, max_conv_tokens, seed):
    """Generate and encode Level 5-7 programmatic Python-tool conversations."""
    train_cands, val_cands = generate_hardmath_conversations(count, seed)
    train_recs, train_long, train_inv = encode_candidates(pool, train_cands, max_conv_tokens, 0)
    val_recs, val_long, val_inv = encode_candidates(pool, val_cands, max_conv_tokens, 0)
    return train_recs, val_recs, make_split_stats(train_recs, train_long, train_inv), make_split_stats(val_recs, val_long, val_inv)


def prepare_replay(replay_file, count, max_conv_tokens, vocab_size):
    """Slice raw pretraining chunks from replay_file starting at REPLAY_START_OFFSET with mask=1."""
    tokens = np.memmap(replay_file, dtype=TOKEN_DTYPE, mode="r")
    total_needed = count * max_conv_tokens
    end_offset = REPLAY_START_OFFSET + total_needed
    if end_offset > len(tokens):
        fail(f"{replay_file} has {len(tokens)} tokens, need at least {end_offset} for replay:{count}")
    chunk_slice = np.asarray(tokens[REPLAY_START_OFFSET:end_offset], dtype=TOKEN_DTYPE)
    if int(chunk_slice.max()) >= vocab_size:
        fail(f"{replay_file} contains token ids outside vocabulary of {vocab_size}")
    ones_mask = bytes([MASK_TRAIN]) * max_conv_tokens
    records = [
        (chunk_slice[i * max_conv_tokens : (i + 1) * max_conv_tokens].tobytes(), ones_mask, max_conv_tokens, max_conv_tokens)
        for i in range(count)
    ]
    val_count = max(MIN_HOLDOUT_VAL, int(round(count * REPLAY_VAL_FRAC))) if count > 1 else 0
    train_recs = records[:-val_count] if val_count else records
    val_recs = records[-val_count:] if val_count else []
    return train_recs, val_recs, make_split_stats(train_recs, 0, 0), make_split_stats(val_recs, 0, 0)


def parse_sources(specs):
    """Parse and validate name:count source specifications into an ordered dictionary."""
    sources = {}
    for spec in specs:
        parts = spec.split(SOURCE_SPEC_SEP)
        if len(parts) != SOURCE_SPEC_PARTS:
            fail(f"invalid --sources item {spec!r}; expected name:count")
        name, raw_count = parts
        if name not in VALID_SOURCES:
            fail(f"unknown source {name!r}; expected one of {', '.join(VALID_SOURCES)}")
        if name in sources:
            fail(f"duplicate source {name!r} in --sources")
        try:
            count = int(raw_count)
        except ValueError:
            fail(f"invalid count in {spec!r}; expected a non-negative integer")
        if count < 0:
            fail(f"count for {name!r} must be non-negative")
        if name in POSITIVE_COUNT_ONLY_SOURCES and count == 0:
            fail(f"{name!r} requires a positive count (cannot use 0)")
        sources[name] = count
    return sources


def validate_inputs(args, sources):
    """Validate all CLI arguments, tokenizer special tokens, and dataset files before doing work."""
    if args.max_conv_tokens <= 0:
        fail("--max-conv-tokens must be positive")
    if not args.tokenizer.is_file() or not args.tokenizer.stat().st_size:
        fail(f"{args.tokenizer} is missing or empty")
    tokenizer = Tokenizer(args.tokenizer)
    vocab_size = len(tokenizer.tokens)
    if vocab_size > MAX_VOCAB:
        fail(f"vocabulary of {vocab_size} exceeds uint16 limit of {MAX_VOCAB}")
    missing_specials = [tok for tok in REQUIRED_SPECIAL_TOKENS if tok not in tokenizer.special_tokens]
    if missing_specials:
        fail(f"{args.tokenizer} is missing required special tokens: {', '.join(missing_specials)}")
    if SRC_PYMATH in sources and args.seed == PYMATH_EVAL_SEED:
        fail(f"--seed {PYMATH_EVAL_SEED} is reserved for pymath evaluation; pick another seed")
    if SRC_HARDMATH in sources and args.seed == HARDMATH_EVAL_SEED:
        fail(f"--seed {HARDMATH_EVAL_SEED} is reserved for hardmath evaluation; pick another seed")

    needs_sft_dir = any(name not in POSITIVE_COUNT_ONLY_SOURCES for name in sources)
    if needs_sft_dir and not args.sft_dir.is_dir():
        fail(f"{args.sft_dir} is not a directory")

    required_globs = {
        SRC_SMOLTALK: [(args.sft_dir / SMOLTALK_DIR, SMOLTALK_TRAIN_GLOB), (args.sft_dir / SMOLTALK_DIR, SMOLTALK_VAL_FILE)],
        SRC_GSM8K: [(args.sft_dir / GSM8K_DIR, GSM8K_TRAIN_GLOB), (args.sft_dir / GSM8K_DIR, GSM8K_VAL_GLOB)],
        SRC_ARC: [
            (args.sft_dir / sub, pat)
            for sub in ARC_SUBDIRS
            for pat in (ARC_TRAIN_GLOB, ARC_VAL_GLOB)
        ],
        SRC_CODEACT: [(args.sft_dir / CODEACT_DIR, CODEACT_GLOB)],
        SRC_OPENCODE: [(args.sft_dir / OPENCODE_DIR, OPENCODE_GLOB)],
        SRC_OPENTRACES_RUNTIME: [(args.sft_dir / OPENTRACES_RUNTIME_DIR, OPENTRACES_GLOB)],
        SRC_OPENTRACES_HERMES: [(args.sft_dir / OPENTRACES_HERMES_DIR, OPENTRACES_GLOB)],
        SRC_OPENTHOUGHTS: [(args.sft_dir / OPENTHOUGHTS_DIR, OPENTHOUGHTS_GLOB)],
    }
    for name in sources:
        for base_dir, pattern in required_globs.get(name, ()):
            matches = sorted(base_dir.glob(pattern)) if base_dir.is_dir() else []
            if not matches:
                fail(f"source {name!r} needs files matching {base_dir / pattern}")

    if SRC_REPLAY in sources:
        if not args.replay_file.is_file() or not args.replay_file.stat().st_size:
            fail(f"--replay-file {args.replay_file} is missing or empty")
        itemsize = np.dtype(TOKEN_DTYPE).itemsize
        byte_size = args.replay_file.stat().st_size
        if byte_size % itemsize != 0:
            fail(f"--replay-file {args.replay_file} size ({byte_size}) is not a multiple of {itemsize}")
        total_tokens = byte_size // itemsize
        needed = REPLAY_START_OFFSET + sources[SRC_REPLAY] * args.max_conv_tokens
        if total_tokens < needed:
            fail(f"--replay-file {args.replay_file} has {total_tokens} tokens, need {needed}")

    return vocab_size


def write_and_verify_split(output_dir, tokens_name, mask_name, records, seed, vocab_size):
    """Shuffle records deterministically, write flat token and mask files, and verify integrity."""
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    tok_path = output_dir / tokens_name
    mask_path = output_dir / mask_name
    with open(tok_path, "wb") as tok_out, open(mask_path, "wb") as mask_out:
        for idx in order:
            tok_bytes, mask_bytes, _, _ = records[idx]
            tok_out.write(tok_bytes)
            mask_out.write(mask_bytes)

    tok_itemsize = np.dtype(TOKEN_DTYPE).itemsize
    mask_itemsize = np.dtype(MASK_DTYPE).itemsize
    tok_bytes_written = tok_path.stat().st_size
    mask_bytes_written = mask_path.stat().st_size
    if tok_bytes_written % tok_itemsize != 0 or mask_bytes_written % mask_itemsize != 0:
        fail(f"corrupt output byte alignment in {tok_path} or {mask_path}")
    num_tokens = tok_bytes_written // tok_itemsize
    num_masks = mask_bytes_written // mask_itemsize
    if num_tokens != num_masks:
        fail(f"{tok_path} has {num_tokens} tokens but {mask_path} has {num_masks} mask entries")
    if num_tokens > 0:
        tok_mm = np.memmap(tok_path, dtype=TOKEN_DTYPE, mode="r")
        mask_mm = np.memmap(mask_path, dtype=MASK_DTYPE, mode="r")
        for start in range(0, num_tokens, VERIFY_CHUNK_TOKENS):
            end = min(start + VERIFY_CHUNK_TOKENS, num_tokens)
            if int(tok_mm[start:end].max()) >= vocab_size:
                fail(f"{tok_path} contains token ids outside vocabulary of {vocab_size}")
            if int(mask_mm[start:end].max()) > MASK_TRAIN:
                fail(f"{mask_path} contains mask values outside {{{MASK_IGNORE}, {MASK_TRAIN}}}")
    return num_tokens


def main():
    """Parse CLI arguments, build selected SFT datasets, and write packed binaries and stats."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-dir", type=Path, required=True, help="directory containing downloaded SFT datasets")
    parser.add_argument("--replay-file", type=Path, required=True, help="pretraining token binary for replay chunks")
    parser.add_argument("--tokenizer", type=Path, required=True, help="path to tokenizer.json")
    parser.add_argument("--sources", nargs="+", required=True, help="list of name:max_convs specs (0 means all available)")
    parser.add_argument("--max-conv-tokens", type=int, required=True, help="drop conversations exceeding this token count")
    parser.add_argument("--seed", type=int, required=True, help="RNG seed for shuffling and pymath generation")
    parser.add_argument("--output", type=Path, required=True, help="directory for token, mask, and stats outputs")
    args = parser.parse_args()

    sources = parse_sources(args.sources)
    vocab_size = validate_inputs(args, sources)
    args.output.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    num_workers = min(MAX_WORKERS, os.cpu_count() or 1)
    train_all = []
    val_all = []
    source_stats = {}

    with Pool(num_workers, init_worker, (args.tokenizer,)) as pool:
        for src_idx, (name, count) in enumerate(sources.items()):
            src_seed = args.seed + (src_idx + 1) * SOURCE_SEED_STRIDE
            if name == SRC_SMOLTALK:
                tr, va, tr_st, va_st = prepare_smoltalk(pool, args.sft_dir, count, args.max_conv_tokens, src_seed)
            elif name == SRC_GSM8K:
                tr, va, tr_st, va_st = prepare_gsm8k(pool, args.sft_dir, count, args.max_conv_tokens, src_seed)
            elif name == SRC_ARC:
                tr, va, tr_st, va_st = prepare_arc(pool, args.sft_dir, count, args.max_conv_tokens, src_seed)
            elif name == SRC_CODEACT:
                tr, va, tr_st, va_st = prepare_codeact(pool, args.sft_dir, count, args.max_conv_tokens, src_seed)
            elif name == SRC_OPENCODE:
                tr, va, tr_st, va_st = prepare_opencode(pool, args.sft_dir, args.output, count, args.max_conv_tokens, src_seed)
            elif name == SRC_OPENTRACES_RUNTIME:
                tr, va, tr_st, va_st = prepare_opentraces(pool, args.sft_dir / OPENTRACES_RUNTIME_DIR, False, count, args.max_conv_tokens, src_seed)
            elif name == SRC_OPENTRACES_HERMES:
                tr, va, tr_st, va_st = prepare_opentraces(pool, args.sft_dir / OPENTRACES_HERMES_DIR, True, count, args.max_conv_tokens, src_seed)
            elif name == SRC_OPENTHOUGHTS:
                tr, va, tr_st, va_st = prepare_openthoughts(pool, args.sft_dir, count, args.max_conv_tokens, src_seed)
            elif name == SRC_PYMATH:
                tr, va, tr_st, va_st = prepare_pymath(pool, count, args.max_conv_tokens, args.seed)
            elif name == SRC_HARDMATH:
                tr, va, tr_st, va_st = prepare_hardmath(pool, count, args.max_conv_tokens, args.seed)
            elif name == SRC_REPLAY:
                tr, va, tr_st, va_st = prepare_replay(args.replay_file, count, args.max_conv_tokens, vocab_size)
            else:
                fail(f"unhandled source {name!r}")
            train_all.extend(tr)
            val_all.extend(va)
            source_stats[name] = {"requested": count, "train": tr_st, "val": va_st}
            print(
                f"{name}: train={tr_st['kept']} ({tr_st['tokens']:,} tok, {tr_st['assistant_tokens']:,} asst, "
                f"drop_long={tr_st['dropped_too_long']}, drop_inv={tr_st['dropped_invalid']}) | "
                f"val={va_st['kept']} ({va_st['tokens']:,} tok)",
                file=sys.stderr,
            )

    if not train_all:
        fail("no training conversations survived filtering")
    train_tokens = write_and_verify_split(args.output, TRAIN_TOKENS_FILE, TRAIN_MASK_FILE, train_all, args.seed, vocab_size)
    val_tokens = write_and_verify_split(args.output, VAL_TOKENS_FILE, VAL_MASK_FILE, val_all, args.seed + VAL_SHUFFLE_SEED_OFFSET, vocab_size)
    train_asst = sum(rec[3] for rec in train_all)
    val_asst = sum(rec[3] for rec in val_all)
    elapsed = time.perf_counter() - started

    stats = {
        "config": {
            "sft_dir": str(args.sft_dir),
            "replay_file": str(args.replay_file),
            "tokenizer": str(args.tokenizer),
            "sources": sources,
            "max_conv_tokens": args.max_conv_tokens,
            "seed": args.seed,
            "output": str(args.output),
        },
        "totals": {
            "train_conversations": len(train_all),
            "train_tokens": train_tokens,
            "train_assistant_tokens": train_asst,
            "train_assistant_fraction": round(train_asst / train_tokens, STATS_FRACTION_DIGITS) if train_tokens else 0.0,
            "val_conversations": len(val_all),
            "val_tokens": val_tokens,
            "val_assistant_tokens": val_asst,
            "val_assistant_fraction": round(val_asst / val_tokens, STATS_FRACTION_DIGITS) if val_tokens else 0.0,
            "elapsed_seconds": round(elapsed, STATS_TIME_DIGITS),
        },
        "sources": source_stats,
    }
    (args.output / STATS_FILE).write_text(json.dumps(stats, indent=JSON_INDENT) + "\n")
    print(
        f"wrote {args.output}: train={len(train_all):,} convs ({train_tokens:,} tok, {train_asst:,} asst) | "
        f"val={len(val_all):,} convs ({val_tokens:,} tok, {val_asst:,} asst) in {elapsed:.1f}s",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
