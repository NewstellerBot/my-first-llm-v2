"""Fast batched evaluation suite for SFT and RL models covering pymath, GSM8K, ARC, code, LM loss, and qualitative samples."""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import zipfile

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow.parquet as pq

from bpe import Tokenizer
from infer import (
    DEFAULT_MAX_TOOL_CALLS,
    GREEDY_TEMPERATURE,
    KVCacheEngine,
    MODEL_SETTINGS,
    TOOL_MODES,
    TOOL_ON,
    python_tool_token_ids,
)
from math_env import (
    THINK_CLOSED_RE,
    THINK_OPEN_RE,
    VALID_LEVELS,
    chat_stop_token_ids,
    format_chat_prompt,
    generate_math_problems,
    load_gsm8k_problems,
    score_math_response,
)
from model import ATTENTION_BACKENDS, build_engram_canon_map, engram_slots_of, forward, load
from train import (
    CONFIG_FILE,
    FLASH_BACKEND,
    FLASH_CONTEXT_MULTIPLE,
    FLASH_PRECISION,
    GPU_PLATFORM,
    MAX_TOKEN_ID,
    PRECISIONS,
    TOKEN_CHECK_CHUNK,
    TOKEN_TYPE,
    WEIGHTS_FILE,
    batch as make_lm_batch,
    fail,
)

# Fixed evaluation constants, held-out seeds, and LM validation window.
PYMATH_EVAL_SEED = 99999
GREEDY_TOP_K = 1
MIN_MAX_LEN = 16
MIN_GEN_TOKENS = 1
PROMPT_SUFFIX_TOKENS = 2
LM_CONTEXT_LEN = 1024
LM_EVAL_TOKENS = 262144
LM_NUM_SEQS = LM_EVAL_TOKENS // LM_CONTEXT_LEN
LM_MAX_BATCH_SIZE = 16
MAX_PPL_LOG = 500.0
CODE_EXEC_TIMEOUT_S = 2.0
NONE_SENTINEL = "none"
JSON_INDENT = 2
RATE_DIGITS = 4
LOSS_DIGITS = 4
TIME_DIGITS = 2
SUMMARY_WIDTH = 78
SUMMARY_RULE = "=" * SUMMARY_WIDTH
SUB_RULE = "-" * SUMMARY_WIDTH

# Relative dataset paths and column names under --sft-dir.
GSM8K_TEST_REL = Path("gsm8k/main/test-00000-of-00001.parquet")
ARC_EASY_TEST_REL = Path("arc/ARC-Easy/test-00000-of-00001.parquet")
ARC_CHALLENGE_TEST_REL = Path("arc/ARC-Challenge/test-00000-of-00001.parquet")
ARC_INSTRUCTION = "Answer with the letter only."
ARC_NUM_SPLITS = 2
COL_QUESTION = "question"
COL_CHOICES = "choices"
COL_ANSWER_KEY = "answerKey"
FIELD_LABEL = "label"
FIELD_TEXT = "text"
FIELD_INPUT = "input"
FIELD_UNIT_TESTS = "unit_tests"

# Regex patterns for ARC choice extraction and fenced Python code extraction.
ARC_LEADING_RE = re.compile(r"^\s*\(?([A-Ea-e1-4])(?:\s*$|\)?\s*[\.\:\)\n])")
ARC_PHRASE_RE = re.compile(r"(?:answer|choice)\s*(?:is(?:\s*:)?|=|:)\s*\**\(?([A-Ea-e1-4])\b", re.IGNORECASE)
ARC_TOKEN_RE = re.compile(r"\b([A-Ea-e1-4])\b")
ARC_ANY_RE = re.compile(r"([A-Ea-e1-4])")
CODE_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
CODE_ANY_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
CODE_OPEN_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*)", re.DOTALL | re.IGNORECASE)

# Six fixed qualitative evaluation prompts covering math, GSM8K, coding, and general chat.
QUALITATIVE_SAMPLES = (
    (
        "pymath_target",
        "Compute: 234 / 23 + 2 - 2/sqrt(2)\nEnd your response with #### followed by the numerical answer.",
    ),
    (
        "pymath_nested",
        "Compute: (exp(2.5) + sqrt(17)) / (cos(1.2) + 3)\nEnd your response with #### followed by the numerical answer.",
    ),
    (
        "gsm8k_sample",
        "A bakery makes 24 muffins per tray. They bake 5 trays in the morning and sell 78 muffins before noon, then bake 3 more trays in the afternoon. How many muffins do they have left?\nEnd your response with #### followed by the final number.",
    ),
    (
        "code_palindrome",
        "Write a Python function `is_palindrome(s)` that ignores case and non-alphanumeric characters and returns True if `s` reads the same forwards and backwards, otherwise False.",
    ),
    (
        "chat_os",
        "Explain the difference between a process and a thread in operating systems in 3 concise bullet points.",
    ),
    (
        "chat_logic",
        "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly? Explain briefly.",
    ),
)

# Errors caught when reading config, tokenizer, or dataset files.
LOAD_ERRORS = (OSError, EOFError, ValueError, KeyError, TypeError, zipfile.BadZipFile)


def _fit_prompts(prompt_list, max_len):
    """Trim any overlong chat prompt before <|user_end|><|assistant_start|> so it fits within max_len."""
    limit = max_len - MIN_GEN_TOKENS
    fitted = []
    truncated = 0
    for ids in prompt_list:
        if len(ids) <= limit:
            fitted.append(ids)
        else:
            keep_prefix = max(1, limit - PROMPT_SUFFIX_TOKENS)
            fitted.append(ids[:keep_prefix] + ids[-PROMPT_SUFFIX_TOKENS:])
            truncated += 1
    return fitted, truncated


def _decode_completion(tokenizer, result, stop_set):
    """Decode generated tokens while stripping a trailing stop token when finished."""
    ids = result.generated_ids
    if result.finished and ids and ids[-1] in stop_set:
        ids = ids[:-1]
    return tokenizer.decode(ids)


def _strip_think(text):
    """Remove closed or unclosed <|think_start|> blocks before answer extraction."""
    cleaned = THINK_CLOSED_RE.sub(" ", text)
    return THINK_OPEN_RE.sub(" ", cleaned).strip()


def _parse_arc_choice(response, valid_labels):
    """Extract the first choice letter or digit (A-E or 1-4) from a model response."""
    cleaned = _strip_think(response)
    if not cleaned:
        return None
    valid_set = {str(lbl).strip().upper() for lbl in valid_labels}

    lead = ARC_LEADING_RE.match(cleaned)
    if lead:
        cand = lead.group(1).upper()
        if not valid_set or cand in valid_set:
            return cand

    phrase = ARC_PHRASE_RE.search(cleaned)
    if phrase:
        cand = phrase.group(1).upper()
        if not valid_set or cand in valid_set:
            return cand

    tokens = [m.upper() for m in ARC_TOKEN_RE.findall(cleaned)]
    for cand in tokens:
        if cand in valid_set:
            return cand
    if tokens:
        return tokens[0]

    for m in ARC_ANY_RE.findall(cleaned):
        cand = m.upper()
        if cand in valid_set:
            return cand
    any_match = ARC_ANY_RE.search(cleaned)
    return any_match.group(1).upper() if any_match else None


def _extract_python_code(response):
    """Extract a Python fenced block from a model response, falling back to raw text."""
    cleaned = _strip_think(response)
    for pattern in (CODE_PY_FENCE_RE, CODE_ANY_FENCE_RE, CODE_OPEN_FENCE_RE):
        match = pattern.search(cleaned)
        if match and match.group(1).strip():
            return match.group(1).strip()
    return cleaned.strip()


def _parse_unit_tests(raw_tests):
    """Convert an OpenCodeInstruct unit_tests field (JSON list, list, or str) into executable Python."""
    if isinstance(raw_tests, list):
        return "\n".join(str(item) for item in raw_tests)
    if isinstance(raw_tests, str):
        stripped = raw_tests.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                return raw_tests
            if isinstance(parsed, list):
                return "\n".join(str(item) for item in parsed)
        return raw_tests
    return ""


def _run_code_tests(code_str, tests_str, workdir):
    """Execute extracted Python code plus unit tests in an isolated subprocess with a hard timeout."""
    if not code_str.strip() or not tests_str.strip():
        return False, False
    script = f"{code_str}\n\n{tests_str}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=CODE_EXEC_TIMEOUT_S,
            cwd=workdir,
        )
    except subprocess.TimeoutExpired:
        return False, True
    except OSError:
        return False, False
    return proc.returncode == 0, False


def _choose_lm_batch_size(requested_batch_size):
    """Select the largest divisor of LM_NUM_SEQS not exceeding min(requested, LM_MAX_BATCH_SIZE)."""
    cap = min(requested_batch_size, LM_MAX_BATCH_SIZE, LM_NUM_SEQS)
    for size in range(cap, 0, -1):
        if LM_NUM_SEQS % size == 0:
            return size
    return 1


def _validate_val_bin(path, vocab_size):
    """Verify a pretraining val.bin file is aligned, long enough for LM_EVAL_TOKENS, and in vocab."""
    if not path.is_file() or not path.stat().st_size:
        fail(f"{path} is missing or empty")
    itemsize = np.dtype(TOKEN_TYPE).itemsize
    if path.stat().st_size % itemsize != 0:
        fail(f"{path} byte size is not a multiple of {itemsize}")
    tokens = np.memmap(path, dtype=TOKEN_TYPE, mode="r")
    needed = LM_EVAL_TOKENS + 1
    if len(tokens) < needed:
        fail(f"{path} has {len(tokens)} tokens, need at least {needed}")
    if vocab_size <= MAX_TOKEN_ID:
        for offset in range(0, needed, TOKEN_CHECK_CHUNK):
            end = min(offset + TOKEN_CHECK_CHUNK, needed)
            if int(tokens[offset:end].max()) >= vocab_size:
                fail(f"{path} has token ids outside vocabulary of {vocab_size}")
    return tokens


def _load_arc_rows(parquet_path, limit):
    """Load ARC test questions, choices, and answer keys up to limit rows."""
    table = pq.read_table(parquet_path, columns=[COL_QUESTION, COL_CHOICES, COL_ANSWER_KEY])
    rows = table.to_pylist()
    if limit > 0:
        rows = rows[:limit]
    records = []
    for idx, row in enumerate(rows):
        question = str(row[COL_QUESTION]).strip()
        choices = row[COL_CHOICES] or {}
        labels = list(choices.get(FIELD_LABEL) or [])
        texts = list(choices.get(FIELD_TEXT) or [])
        answer_key = str(row[COL_ANSWER_KEY]).strip().upper()
        if not question or not labels or len(labels) != len(texts) or not answer_key:
            fail(f"malformed ARC row {idx} in {parquet_path}")
        lines = [question]
        for label, text in zip(labels, texts):
            lines.append(f"{label}. {text}")
        lines.append(ARC_INSTRUCTION)
        records.append({"prompt": "\n".join(lines), "labels": labels, "answer": answer_key})
    return records


def _load_opencode_rows(jsonl_path, limit):
    """Read up to limit OpenCodeInstruct evaluation rows from a JSONL file."""
    rows = []
    with open(jsonl_path) as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except ValueError as err:
                fail(f"invalid JSON on line {line_no} of {jsonl_path}: {err}")
            if not isinstance(rec, dict) or FIELD_INPUT not in rec or FIELD_UNIT_TESTS not in rec:
                fail(f"line {line_no} of {jsonl_path} lacks {FIELD_INPUT!r} or {FIELD_UNIT_TESTS!r}")
            rows.append(rec)
            if limit > 0 and len(rows) >= limit:
                break
    if not rows:
        fail(f"{jsonl_path} contains no evaluation rows")
    return rows


def _eval_math_suite(engine, tokenizer, problems, args, stop_tokens, tool_tokens, include_levels):
    """Run greedy batched math generation with optional Python tool and aggregate accuracy and tool stats."""
    raw_prompts = [format_chat_prompt(tokenizer, prob["prompt"]) for prob in problems]
    prompts, truncated = _fit_prompts(raw_prompts, args.max_len)
    results = engine.generate(
        prompts=prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=GREEDY_TEMPERATURE,
        top_k=GREEDY_TOP_K,
        stop_tokens=stop_tokens,
        seed=args.seed,
        python_tool_tokens=tool_tokens,
        max_tool_calls=DEFAULT_MAX_TOOL_CALLS,
        tokenizer=tokenizer,
    )
    stop_set = frozenset(stop_tokens)
    correct_total = 0
    used_tool_count = 0
    tool_ok_problems = 0
    tool_calls_total = 0
    tool_calls_ok = 0
    level_counts = {str(lvl): {"n": 0, "correct": 0} for lvl in VALID_LEVELS} if include_levels else None

    for prob, res in zip(problems, results):
        text = _decode_completion(tokenizer, res, stop_set)
        scored = score_math_response(text, prob["answer"], res.tool_calls)
        if scored["correct"]:
            correct_total += 1
        if scored["used_tool"]:
            used_tool_count += 1
        if scored["tool_ok"]:
            tool_ok_problems += 1
        tool_calls_total += len(res.tool_calls)
        tool_calls_ok += sum(1 for code, ok, _ in res.tool_calls if bool(str(code).strip()) and bool(ok))
        if include_levels:
            key = str(prob["level"])
            level_counts[key]["n"] += 1
            if scored["correct"]:
                level_counts[key]["correct"] += 1

    total = len(problems)
    summary = {
        "n": total,
        "correct": correct_total,
        "accuracy": round(correct_total / total, RATE_DIGITS) if total else 0.0,
        "tool_call_rate": round(used_tool_count / total, RATE_DIGITS) if total else 0.0,
        "tool_success_rate": round(tool_calls_ok / tool_calls_total, RATE_DIGITS) if tool_calls_total else 0.0,
        "tool_ok_problem_rate": round(tool_ok_problems / used_tool_count, RATE_DIGITS) if used_tool_count else 0.0,
        "tool_calls_total": tool_calls_total,
        "tool_calls_ok": tool_calls_ok,
        "truncated_prompts": truncated,
    }
    if include_levels:
        per_level = {}
        for lvl_key, stats in level_counts.items():
            lvl_n = stats["n"]
            per_level[lvl_key] = {
                "n": lvl_n,
                "correct": stats["correct"],
                "accuracy": round(stats["correct"] / lvl_n, RATE_DIGITS) if lvl_n else 0.0,
            }
        summary["per_level"] = per_level
    return summary


def _eval_arc_split(engine, tokenizer, rows, args, stop_tokens):
    """Evaluate one ARC split via greedy chat generation and return count and accuracy metrics."""
    raw_prompts = [format_chat_prompt(tokenizer, row["prompt"]) for row in rows]
    prompts, truncated = _fit_prompts(raw_prompts, args.max_len)
    results = engine.generate(
        prompts=prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=GREEDY_TEMPERATURE,
        top_k=GREEDY_TOP_K,
        stop_tokens=stop_tokens,
        seed=args.seed,
        python_tool_tokens=None,
        max_tool_calls=0,
        tokenizer=tokenizer,
    )
    stop_set = frozenset(stop_tokens)
    correct = 0
    for row, res in zip(rows, results):
        text = _decode_completion(tokenizer, res, stop_set)
        pred = _parse_arc_choice(text, row["labels"])
        if pred == row["answer"]:
            correct += 1
    total = len(rows)
    return {
        "n": total,
        "correct": correct,
        "accuracy": round(correct / total, RATE_DIGITS) if total else 0.0,
        "truncated_prompts": truncated,
    }


def _eval_code(engine, tokenizer, rows, args, stop_tokens):
    """Generate Python solutions greedily and measure exact pass@1 against isolated unit tests."""
    raw_prompts = [format_chat_prompt(tokenizer, str(row[FIELD_INPUT]).strip()) for row in rows]
    prompts, truncated = _fit_prompts(raw_prompts, args.max_len)
    results = engine.generate(
        prompts=prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=GREEDY_TEMPERATURE,
        top_k=GREEDY_TOP_K,
        stop_tokens=stop_tokens,
        seed=args.seed,
        python_tool_tokens=None,
        max_tool_calls=0,
        tokenizer=tokenizer,
    )
    stop_set = frozenset(stop_tokens)
    passed = 0
    timed_out = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        for row, res in zip(rows, results):
            text = _decode_completion(tokenizer, res, stop_set)
            code_str = _extract_python_code(text)
            tests_str = _parse_unit_tests(row[FIELD_UNIT_TESTS])
            ok, was_timeout = _run_code_tests(code_str, tests_str, tmpdir)
            if ok:
                passed += 1
            if was_timeout:
                timed_out += 1
    total = len(rows)
    return {
        "n": total,
        "passed": passed,
        "pass_at_1": round(passed / total, RATE_DIGITS) if total else 0.0,
        "timed_out": timed_out,
        "truncated_prompts": truncated,
    }


def _eval_lm(params, config, climbmix_tokens, code_tokens, args, engram_canon=None):
    """Compute 1,024-token held-out cross-entropy loss on 262,144 tokens of climbmix and code splits."""
    dtype = PRECISIONS[args.precision]
    num_heads = int(config["num_heads"])
    rotary_base = float(config["rotary_base"])
    attention_scale = float(config["attention_scale"])
    lm_batch_size = _choose_lm_batch_size(args.batch_size)
    batch_tokens = lm_batch_size * LM_CONTEXT_LEN

    @jax.jit
    def batch_loss(p, x, y):
        """Compute mean next-token cross-entropy over one (batch, context_len) block."""
        scores = forward(p, x, num_heads, dtype, args.attention, rotary_base, attention_scale, engram_canon)
        target = jnp.take_along_axis(scores, y[..., None], axis=-1)[..., 0]
        return jnp.mean(jax.nn.logsumexp(scores, axis=-1) - target)

    def eval_stream(tokens):
        """Average cross-entropy across LM_EVAL_TOKENS tokens in fixed-shape batches."""
        losses = [
            float(batch_loss(params, *make_lm_batch(tokens, start, lm_batch_size, LM_CONTEXT_LEN)))
            for start in range(0, LM_EVAL_TOKENS, batch_tokens)
        ]
        mean_loss = sum(losses) / len(losses)
        ppl = math.exp(mean_loss) if math.isfinite(mean_loss) and mean_loss <= MAX_PPL_LOG else None
        return {
            "loss": round(mean_loss, LOSS_DIGITS),
            "perplexity": round(ppl, LOSS_DIGITS) if ppl is not None else None,
            "tokens": LM_EVAL_TOKENS,
            "context_len": LM_CONTEXT_LEN,
        }

    return {
        "climbmix": eval_stream(climbmix_tokens),
        "code": eval_stream(code_tokens),
    }


def _eval_samples(engine, tokenizer, args, stop_tokens, tool_tokens):
    """Run the 6 fixed qualitative prompts and return responses and tool traces."""
    raw_prompts = [format_chat_prompt(tokenizer, prompt_text) for _, prompt_text in QUALITATIVE_SAMPLES]
    prompts, _ = _fit_prompts(raw_prompts, args.max_len)
    results = engine.generate(
        prompts=prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=GREEDY_TEMPERATURE,
        top_k=GREEDY_TOP_K,
        stop_tokens=stop_tokens,
        seed=args.seed,
        python_tool_tokens=tool_tokens,
        max_tool_calls=DEFAULT_MAX_TOOL_CALLS,
        tokenizer=tokenizer,
    )
    stop_set = frozenset(stop_tokens)
    outputs = []
    for (name, prompt_text), res in zip(QUALITATIVE_SAMPLES, results):
        outputs.append(
            {
                "name": name,
                "prompt": prompt_text,
                "response": _decode_completion(tokenizer, res, stop_set),
                "tool_calls": [
                    {"code": code, "ok": bool(ok), "output": out} for code, ok, out in res.tool_calls
                ],
                "finished": bool(res.finished),
            }
        )
    return outputs


def _format_summary_table(summary):
    """Render a compact one-block stdout summary table of all evaluation metrics."""
    meta = summary["meta"]
    lines = [
        SUMMARY_RULE,
        f"EVAL SUMMARY | model={meta['model']} | {meta['precision']}/{meta['attention']} | tool={meta['python_tool']}",
        SUB_RULE,
    ]
    if "pymath" in summary:
        pm = summary["pymath"]
        lvls = " ".join(f"L{k}={pm['per_level'][str(k)]['accuracy']:.3f}" for k in VALID_LEVELS)
        lines.append(
            f"pymath       | acc={pm['accuracy']:.4f} ({pm['correct']}/{pm['n']}) | {lvls} | "
            f"tool={pm['tool_call_rate']:.3f} ok={pm['tool_success_rate']:.3f}"
        )
    if "gsm8k" in summary:
        g = summary["gsm8k"]
        lines.append(
            f"gsm8k        | acc={g['accuracy']:.4f} ({g['correct']}/{g['n']}) | "
            f"tool={g['tool_call_rate']:.3f} ok={g['tool_success_rate']:.3f}"
        )
    if "arc" in summary:
        a = summary["arc"]
        e = a["easy"]
        c = a["challenge"]
        lines.append(
            f"arc          | avg={a['average_accuracy']:.4f} | "
            f"easy={e['accuracy']:.4f} ({e['correct']}/{e['n']}) | "
            f"chal={c['accuracy']:.4f} ({c['correct']}/{c['n']})"
        )
    if "code" in summary:
        cd = summary["code"]
        lines.append(
            f"code         | pass@1={cd['pass_at_1']:.4f} ({cd['passed']}/{cd['n']}) | timeout={cd['timed_out']}"
        )
    lm = summary["lm"]
    lines.append(
        f"lm_val_loss  | climbmix={lm['climbmix']['loss']:.4f} | code={lm['code']['loss']:.4f} "
        f"({LM_EVAL_TOKENS} tok @ {LM_CONTEXT_LEN})"
    )
    lines.append(f"samples      | {len(summary['samples'])} qualitative prompts saved -> {meta['output']}")
    lines.append(f"elapsed      | {meta['elapsed_seconds']:.2f}s")
    lines.append(SUMMARY_RULE)
    return "\n".join(lines)


def _validate_inputs(args):
    """Validate all CLI flags, model artifacts, tokenizer tokens, and dataset inputs before work."""
    for name in ("batch_size", "max_len", "max_new_tokens"):
        if getattr(args, name) <= 0:
            fail(f"--{name.replace('_', '-')} must be positive")
    if args.max_len < MIN_MAX_LEN:
        fail(f"--max-len must be at least {MIN_MAX_LEN}")
    for name in ("arc_n", "gsm8k_n", "pymath_n", "code_n"):
        if getattr(args, name) < 0:
            fail(f"--{name.replace('_', '-')} must not be negative")

    if args.attention == FLASH_BACKEND:
        if args.precision != FLASH_PRECISION:
            fail(f"--attention {FLASH_BACKEND} requires --precision {FLASH_PRECISION}")
        if args.max_len % FLASH_CONTEXT_MULTIPLE != 0:
            fail(f"--attention {FLASH_BACKEND} requires an even --max-len")
        if LM_CONTEXT_LEN % FLASH_CONTEXT_MULTIPLE != 0:
            fail(f"--attention {FLASH_BACKEND} requires an even LM context length")
        if jax.devices()[0].platform != GPU_PLATFORM:
            fail(f"--attention {FLASH_BACKEND} requires a GPU")

    if args.output.exists() and args.output.is_dir():
        fail(f"--output {args.output} is an existing directory")
    if args.output.parent.exists() and not args.output.parent.is_dir():
        fail(f"parent of --output ({args.output.parent}) is not a directory")

    weights_path = args.model / WEIGHTS_FILE
    config_path = args.model / CONFIG_FILE
    for path in (args.tokenizer, weights_path, config_path):
        if not path.is_file() or not path.stat().st_size:
            fail(f"{path} is missing or empty")

    try:
        config = json.loads(config_path.read_text())
    except LOAD_ERRORS as err:
        fail(f"{config_path} is not readable: {err}")
    if not isinstance(config, dict):
        fail(f"{config_path} must contain a JSON object")
    missing_cfg = [key for key in MODEL_SETTINGS if key not in config]
    if missing_cfg:
        fail(f"{config_path} is missing required keys: {', '.join(missing_cfg)}")

    try:
        tokenizer = Tokenizer(args.tokenizer)
    except LOAD_ERRORS as err:
        fail(f"{args.tokenizer} is not a readable tokenizer: {err}")
    vocab_size = len(tokenizer.tokens)
    if int(config["vocab_size"]) != vocab_size:
        fail(f"tokenizer has {vocab_size} tokens but model config has {config['vocab_size']}")

    try:
        format_chat_prompt(tokenizer, "")
        stop_tokens = chat_stop_token_ids(tokenizer)
    except ValueError as err:
        fail(str(err))

    tool_tokens = None
    if args.python_tool == TOOL_ON:
        try:
            tool_tokens = python_tool_token_ids(tokenizer)
        except ValueError as err:
            fail(str(err))

    if args.gsm8k_n > 0 or args.arc_n > 0:
        if not args.sft_dir.is_dir():
            fail(f"--sft-dir {args.sft_dir} is not a directory")
    if args.gsm8k_n > 0:
        gsm8k_path = args.sft_dir / GSM8K_TEST_REL
        if not gsm8k_path.is_file() or not gsm8k_path.stat().st_size:
            fail(f"GSM8K test parquet is missing or empty: {gsm8k_path}")
    if args.arc_n > 0:
        for rel in (ARC_EASY_TEST_REL, ARC_CHALLENGE_TEST_REL):
            arc_path = args.sft_dir / rel
            if not arc_path.is_file() or not arc_path.stat().st_size:
                fail(f"ARC test parquet is missing or empty: {arc_path}")

    code_rows = None
    if args.opencode_eval != NONE_SENTINEL:
        opencode_path = Path(args.opencode_eval)
        if not opencode_path.is_file() or not opencode_path.stat().st_size:
            fail(f"--opencode-eval file is missing or empty: {opencode_path}")
        if args.code_n > 0:
            code_rows = _load_opencode_rows(opencode_path, args.code_n)

    climbmix_tokens = _validate_val_bin(args.climbmix_val, vocab_size)
    code_tokens = _validate_val_bin(args.code_val, vocab_size)
    return config, tokenizer, stop_tokens, tool_tokens, code_rows, climbmix_tokens, code_tokens


def main():
    """Parse CLI arguments, run all requested benchmarks, print summary table, and write JSON output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help=f"directory with {WEIGHTS_FILE} and {CONFIG_FILE}")
    parser.add_argument("--tokenizer", type=Path, required=True, help="path to tokenizer.json")
    parser.add_argument("--sft-dir", type=Path, required=True, help="directory containing downloaded SFT datasets")
    parser.add_argument("--climbmix-val", type=Path, required=True, help="path to climbmix val.bin")
    parser.add_argument("--code-val", type=Path, required=True, help="path to code val.bin")
    parser.add_argument("--opencode-eval", type=str, required=True, help=f"path to opencode_eval.jsonl or {NONE_SENTINEL!r}")
    parser.add_argument("--output", type=Path, required=True, help="path to write JSON evaluation summary")
    parser.add_argument("--batch-size", type=int, required=True, help="prompts decoded in parallel")
    parser.add_argument("--max-len", type=int, required=True, help="KV cache sequence length ceiling")
    parser.add_argument("--max-new-tokens", type=int, required=True, help="maximum generated tokens per prompt")
    parser.add_argument("--precision", choices=PRECISIONS, required=True, help="compute dtype")
    parser.add_argument("--attention", choices=ATTENTION_BACKENDS, required=True, help="attention backend")
    parser.add_argument("--python-tool", choices=TOOL_MODES, required=True, help="enable or disable Python tool use")
    parser.add_argument("--arc-n", type=int, required=True, help="number of ARC-Easy and ARC-Challenge test items each")
    parser.add_argument("--gsm8k-n", type=int, required=True, help="number of GSM8K test problems (0 to skip)")
    parser.add_argument("--pymath-n", type=int, required=True, help="number of procedural pymath problems (0 to skip)")
    parser.add_argument("--code-n", type=int, required=True, help="number of OpenCodeInstruct problems (0 to skip)")
    parser.add_argument("--seed", type=int, required=True, help="RNG seed for generation calls")
    args = parser.parse_args()

    config, tokenizer, stop_tokens, tool_tokens, code_rows, climbmix_tokens, code_tokens = _validate_inputs(args)

    started = time.perf_counter()
    try:
        params = load(args.model / WEIGHTS_FILE)
    except LOAD_ERRORS as err:
        fail(f"{args.model / WEIGHTS_FILE} is not readable: {err}")
    try:
        engine = KVCacheEngine(
            params=params,
            config=config,
            dtype=PRECISIONS[args.precision],
            backend=args.attention,
            max_len=args.max_len,
            batch_size=args.batch_size,
            tokenizer=tokenizer,
        )
    except ValueError as err:
        fail(f"failed to initialize inference engine: {err}")

    summary = {
        "meta": {
            "model": str(args.model),
            "tokenizer": str(args.tokenizer),
            "precision": args.precision,
            "attention": args.attention,
            "python_tool": args.python_tool,
            "batch_size": args.batch_size,
            "max_len": args.max_len,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
            "pymath_eval_seed": PYMATH_EVAL_SEED,
            "output": str(args.output),
        }
    }

    if args.pymath_n > 0:
        pymath_problems = generate_math_problems(args.pymath_n, seed=PYMATH_EVAL_SEED)
        summary["pymath"] = _eval_math_suite(engine, tokenizer, pymath_problems, args, stop_tokens, tool_tokens, True)

    if args.gsm8k_n > 0:
        gsm8k_problems = load_gsm8k_problems(args.sft_dir / GSM8K_TEST_REL, limit=args.gsm8k_n)
        summary["gsm8k"] = _eval_math_suite(engine, tokenizer, gsm8k_problems, args, stop_tokens, tool_tokens, False)

    if args.arc_n > 0:
        easy_rows = _load_arc_rows(args.sft_dir / ARC_EASY_TEST_REL, args.arc_n)
        chal_rows = _load_arc_rows(args.sft_dir / ARC_CHALLENGE_TEST_REL, args.arc_n)
        easy_res = _eval_arc_split(engine, tokenizer, easy_rows, args, stop_tokens)
        chal_res = _eval_arc_split(engine, tokenizer, chal_rows, args, stop_tokens)
        total_n = easy_res["n"] + chal_res["n"]
        total_correct = easy_res["correct"] + chal_res["correct"]
        summary["arc"] = {
            "easy": easy_res,
            "challenge": chal_res,
            "n": total_n,
            "correct": total_correct,
            "accuracy": round(total_correct / total_n, RATE_DIGITS) if total_n else 0.0,
            "average_accuracy": round((easy_res["accuracy"] + chal_res["accuracy"]) / ARC_NUM_SPLITS, RATE_DIGITS),
        }

    if args.code_n > 0 and code_rows is not None:
        summary["code"] = _eval_code(engine, tokenizer, code_rows, args, stop_tokens)

    engram_canon = build_engram_canon_map(tokenizer) if engram_slots_of(params) > 0 else None
    summary["lm"] = _eval_lm(params, config, climbmix_tokens, code_tokens, args, engram_canon)
    summary["samples"] = _eval_samples(engine, tokenizer, args, stop_tokens, tool_tokens)
    summary["meta"]["elapsed_seconds"] = round(time.perf_counter() - started, TIME_DIGITS)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=JSON_INDENT, ensure_ascii=False) + "\n")
    print(_format_summary_table(summary))


if __name__ == "__main__":
    main()
