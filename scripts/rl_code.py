"""Post-train the model with Group Relative Policy Optimization (GRPO) on OpenCodeInstruct unit tests."""

import argparse
import ast
import concurrent.futures
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow.parquet as pq

from bpe import Tokenizer
from infer import GREEDY_TEMPERATURE, KVCacheEngine
from math_env import THINK_CLOSED_RE, THINK_OPEN_RE, chat_stop_token_ids, format_chat_prompt
from model import (
    ATTENTION_BACKENDS,
    BLOCK_MEMORY,
    DEFAULT_ENGRAM_SLOTS,
    DEFAULT_MTP_TOKENS,
    DEFAULT_STREAMS,
    build_engram_canon_map,
    flatten,
    init,
    save,
    unflatten,
)
from rl_grpo import (
    FLOAT_START_SETTINGS,
    GREEDY_TOP_K,
    INITIAL_STEP,
    INT_START_SETTINGS,
    MAX_ROLLOUT_BATCH_SIZE,
    MAX_SAMPLES_PER_SNAPSHOT,
    MIDPOINT_DIVISOR,
    MIN_GROUP_SIZE,
    MIN_MAX_LEN,
    NO_TOOL_CALLS,
    ONE,
    RL_LOG_FILE,
    SAMPLES_FILE,
    SEED_STRIDE,
    STAGE_END,
    STAGE_MID,
    STAGE_START,
    ShuffledProblemPool,
    compute_group_advantages,
    fit_prompts,
    make_grpo_step_fn,
    make_logprobs_fn,
    make_ref_weights,
    pack_rollouts,
)
from sft import (
    FIRST_STEP,
    FORWARD_FNS,
    LOAD_ERRORS,
    MASK_COMPUTE_TYPE,
    MAX_CLIP_SCALE,
    MIN_ROTARY_BASE,
    SHAPE_SEED,
    ZERO,
    load_start_weights,
)
from train import (
    BLANK,
    CONFIG_FILE,
    CONFIG_INDENT,
    FLASH_BACKEND,
    FLASH_CONTEXT_MULTIPLE,
    FLASH_PRECISION,
    GPU_PLATFORM,
    INDEX_TYPE,
    PRECISIONS,
    SCALAR_TYPE,
    STEP_TYPE,
    WEIGHTS_FILE,
    fail,
    lr_scale,
)

# OpenCodeInstruct dataset schema, split holdout, and prompt length limits matching prepare_sft.py.
OPENCODE_GLOB = "train-*.parquet"
COL_ID = "id"
COL_INPUT = "input"
COL_UNIT_TESTS = "unit_tests"
COL_AVG_TEST_SCORE = "average_test_score"
OPENCODE_COLUMNS = (COL_ID, COL_INPUT, COL_UNIT_TESTS, COL_AVG_TEST_SCORE)
OPENCODE_PASS_SCORE = "1.0"
OPENCODE_VAL_COUNT = 2000
MAX_PROMPT_TOKENS = 256
CHAT_PROMPT_OVERHEAD = 4
EVAL_ID_PREFIX = "eval_"

# Regex patterns matching eval_sft.py for fenced and raw Python code extraction.
CODE_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
CODE_ANY_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
CODE_OPEN_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*)", re.DOTALL | re.IGNORECASE)
CODE_FENCE_PATTERNS = (CODE_PY_FENCE_RE, CODE_ANY_FENCE_RE, CODE_OPEN_FENCE_RE)

# Parallel sandboxed unit-test execution limits, worker pool settings, and reward bounds.
MAX_EVAL_WORKERS = 16
POOL_START_METHOD = "forkserver"
CODE_EXEC_TIMEOUT_S = 2.0
SUBPROCESS_FSIZE_BYTES = 4 * 1024 * 1024
SUBPROCESS_CPU_SLACK_S = 1
MIN_CPU_LIMIT_S = 1
NONCE_BYTES = 8
SUBPROCESS_ENCODING = "utf-8"
SUBPROCESS_ERRORS = "replace"
PYTHON_ISOLATED_FLAG = "-I"
PYTHON_CMD_FLAG = "-c"
STATUS_OK = "OK"
MARKER_SEP = ":"
MARKER_PARTS = 4
REWARD_ZERO = 0.0
REWARD_MAX = 1.0
ALL_PASS_WEIGHT = 0.5
PASS_FRAC_WEIGHT = 0.5
DEFAULT_FORMAT_BONUS = 0.0
CALLABLE_AST_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
AST_PARSE_ERRORS = (SyntaxError, ValueError, TypeError, MemoryError, RecursionError)

# Isolated subprocess script that executes solution code then each unit test independently.
SUBPROCESS_RUNNER = "\n".join(
    (
        "import io, json, resource, sys",
        "payload = json.loads(sys.stdin.read())",
        "code = payload['code']",
        "tests = payload['tests']",
        "nonce = payload['nonce']",
        "fsize = payload['fsize_limit']",
        "cpu_s = payload['cpu_limit']",
        "try:",
        "    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))",
        "    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))",
        "except (OSError, ValueError):",
        "    pass",
        "real_out = sys.stdout",
        "sys.stdin = io.StringIO('')",
        "sys.stdout = io.StringIO()",
        "sys.stderr = io.StringIO()",
        "ns = {'__name__': '__solution__'}",
        "try:",
        "    exec(compile(code, '<solution>', 'exec'), ns, ns)",
        "except BaseException:",
        "    real_out.write(f'\\n{nonce}:FAIL:0:{len(tests)}\\n')",
        "    real_out.flush()",
        "    sys.exit(0)",
        "passed = 0",
        "for test_code in tests:",
        "    try:",
        "        exec(compile(test_code, '<test>', 'exec'), ns, ns)",
        "        passed += 1",
        "    except BaseException:",
        "        pass",
        "real_out.write(f'\\n{nonce}:OK:{passed}:{len(tests)}\\n')",
        "real_out.flush()",
    )
)

# CSV log schema for verifiable coding GRPO training and held-out evaluations.
RL_LOG_FORMATS = {
    "step": "{}",
    "seconds": "{:.1f}",
    "mean_reward": "{:.4f}",
    "train_pass1": "{:.4f}",
    "train_test_frac": "{:.4f}",
    "exec_ok_rate": "{:.4f}",
    "timeout_rate": "{:.4f}",
    "active_groups": "{:.4f}",
    "mean_gen_len": "{:.1f}",
    "pg_loss": "{:.4f}",
    "kl": "{:.4f}",
    "grad_norm": "{:.4f}",
    "clip_frac": "{:.4f}",
    "lr_scale": "{:.4f}",
    "eval_pass1": "{:.4f}",
    "eval_test_frac": "{:.4f}",
}


def decode_completion(tokenizer, result, stop_set):
    """Decode generated tokens while stripping a trailing stop token when finished."""
    ids = result.generated_ids
    if result.finished and ids and ids[-1] in stop_set:
        ids = ids[:-1]
    return tokenizer.decode(ids)


def extract_python_code(response):
    """Extract a fenced Python code block from a model response, falling back to raw text."""
    cleaned = THINK_CLOSED_RE.sub(" ", response)
    cleaned = THINK_OPEN_RE.sub(" ", cleaned).strip()
    for pattern in CODE_FENCE_PATTERNS:
        match = pattern.search(cleaned)
        if match and match.group(1).strip():
            return match.group(1).strip()
    return cleaned.strip()


def parse_unit_tests_list(raw_tests):
    """Parse an OpenCodeInstruct unit_tests field into a non-empty list of test strings or None."""
    parsed = raw_tests
    if isinstance(raw_tests, str):
        stripped = raw_tests.strip()
        if not stripped:
            return None
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return None
    if not isinstance(parsed, list) or not parsed:
        return None
    tests = []
    for item in parsed:
        if not isinstance(item, str) or not item.strip():
            return None
        tests.append(item)
    return tests


def _compute_code_reward(pass_frac, all_pass, exec_ok, defines_callable, format_bonus):
    """Map execution status, full-pass bonus, and pass fraction into a bounded reward in [0.0, 1.0]."""
    if not exec_ok:
        return REWARD_ZERO
    test_score = ALL_PASS_WEIGHT * float(all_pass) + PASS_FRAC_WEIGHT * pass_frac
    if defines_callable and format_bonus > REWARD_ZERO:
        return float(format_bonus + (REWARD_MAX - format_bonus) * test_score)
    return float(test_score)


def _eval_one_code(task):
    """Evaluate one extracted solution against its unit tests in an isolated subprocess."""
    response, unit_tests, format_bonus, timeout_s = task
    total = len(unit_tests)
    code = extract_python_code(response)
    base = {
        "code": code,
        "passed": INITIAL_STEP,
        "total": total,
        "pass_frac": REWARD_ZERO,
        "all_pass": False,
        "compiled": False,
        "exec_ok": False,
        "defines_callable": False,
        "timed_out": False,
        "reward": REWARD_ZERO,
    }
    if not code or total == INITIAL_STEP:
        return base

    try:
        tree = ast.parse(code)
    except AST_PARSE_ERRORS:
        return base

    defines_callable = any(isinstance(node, CALLABLE_AST_NODES) for node in ast.walk(tree))
    base["compiled"] = True
    base["defines_callable"] = defines_callable

    nonce = secrets.token_hex(NONCE_BYTES)
    cpu_limit = max(MIN_CPU_LIMIT_S, math.ceil(timeout_s) + SUBPROCESS_CPU_SLACK_S)
    payload = json.dumps(
        {
            "code": code,
            "tests": unit_tests,
            "nonce": nonce,
            "fsize_limit": SUBPROCESS_FSIZE_BYTES,
            "cpu_limit": cpu_limit,
        }
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        proc = None
        try:
            proc = subprocess.Popen(
                [sys.executable, PYTHON_ISOLATED_FLAG, PYTHON_CMD_FLAG, SUBPROCESS_RUNNER],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding=SUBPROCESS_ENCODING,
                errors=SUBPROCESS_ERRORS,
                cwd=tmpdir,
                start_new_session=True,
            )
            stdout_text, _ = proc.communicate(input=payload, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                try:
                    proc.communicate()
                except OSError:
                    pass
            base["timed_out"] = True
            return base
        except OSError:
            return base

    prefix = f"{nonce}{MARKER_SEP}"
    marker_lines = [line for line in stdout_text.splitlines() if line.startswith(prefix)]
    if not marker_lines:
        return base
    parts = marker_lines[-1].split(MARKER_SEP)
    if len(parts) != MARKER_PARTS:
        return base
    _, status, raw_passed, raw_total = parts
    if status != STATUS_OK:
        return base
    try:
        passed = int(raw_passed)
        reported_total = int(raw_total)
    except ValueError:
        return base
    if reported_total != total or not INITIAL_STEP <= passed <= total:
        return base

    pass_frac = passed / total
    all_pass = passed == total
    reward = _compute_code_reward(pass_frac, all_pass, True, defines_callable, format_bonus)
    return {
        "code": code,
        "passed": passed,
        "total": total,
        "pass_frac": pass_frac,
        "all_pass": all_pass,
        "compiled": True,
        "exec_ok": True,
        "defines_callable": defines_callable,
        "timed_out": False,
        "reward": reward,
    }


def score_code_batch(
    responses,
    unit_tests_list,
    format_bonus=DEFAULT_FORMAT_BONUS,
    timeout_s=CODE_EXEC_TIMEOUT_S,
    max_workers=MAX_EVAL_WORKERS,
    executor=None,
):
    """Score a batch of coding responses against unit tests in parallel isolated subprocesses."""
    if len(responses) != len(unit_tests_list):
        raise ValueError(f"responses ({len(responses)}) and unit_tests_list ({len(unit_tests_list)}) lengths differ")
    if not math.isfinite(format_bonus) or format_bonus < REWARD_ZERO or format_bonus >= REWARD_MAX:
        raise ValueError(f"format_bonus must be in [{REWARD_ZERO}, {REWARD_MAX}), got {format_bonus}")
    if not math.isfinite(timeout_s) or timeout_s <= REWARD_ZERO:
        raise ValueError(f"timeout_s must be positive, got {timeout_s}")
    if max_workers <= INITIAL_STEP:
        raise ValueError(f"max_workers must be positive, got {max_workers}")
    if not responses:
        return []

    tasks = [(resp, list(tests), float(format_bonus), float(timeout_s)) for resp, tests in zip(responses, unit_tests_list)]
    if executor is not None:
        return list(executor.map(_eval_one_code, tasks))

    workers = min(max_workers, len(tasks))
    mp_context = multiprocessing.get_context(POOL_START_METHOD)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=mp_context) as pool:
        return list(pool.map(_eval_one_code, tasks))


def load_opencode_eval_problems(eval_jsonl, limit):
    """Load exactly limit held-out OpenCodeInstruct evaluation problems from JSONL."""
    problems = []
    with open(eval_jsonl) as fh:
        for line_no, line in enumerate(fh, start=FIRST_STEP):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except ValueError as err:
                fail(f"invalid JSON on line {line_no} of {eval_jsonl}: {err}")
            if not isinstance(rec, dict) or COL_INPUT not in rec or COL_UNIT_TESTS not in rec:
                fail(f"line {line_no} of {eval_jsonl} lacks {COL_INPUT!r} or {COL_UNIT_TESTS!r}")
            prompt = str(rec[COL_INPUT]).strip()
            if not prompt:
                fail(f"line {line_no} of {eval_jsonl} has an empty {COL_INPUT!r}")
            unit_tests = parse_unit_tests_list(rec[COL_UNIT_TESTS])
            if unit_tests is None:
                fail(f"line {line_no} of {eval_jsonl} has invalid or empty {COL_UNIT_TESTS!r}")
            raw_id = rec.get(COL_ID)
            prob_id = str(raw_id) if raw_id is not None and str(raw_id).strip() else f"{EVAL_ID_PREFIX}{len(problems):05d}"
            problems.append({"id": prob_id, "prompt": prompt, "unit_tests": unit_tests})
            if len(problems) >= limit:
                break
    if len(problems) < limit:
        fail(f"{eval_jsonl} has only {len(problems)} problems, need --eval-n {limit}")
    return problems


def load_opencode_train_problems(opencode_dir, tokenizer, eval_ids, eval_prompts):
    """Load passing OpenCodeInstruct train rows excluding the last 2,000 val holdout and overlong prompts."""
    files = sorted(opencode_dir.glob(OPENCODE_GLOB))
    if not files:
        fail(f"--opencode-dir {opencode_dir} contains no files matching {OPENCODE_GLOB}")

    passing = []
    for path in files:
        try:
            table = pq.read_table(path, columns=list(OPENCODE_COLUMNS))
        except LOAD_ERRORS as err:
            fail(f"failed reading {path}: {err}")
        ids = table.column(COL_ID).to_pylist()
        inputs = table.column(COL_INPUT).to_pylist()
        tests = table.column(COL_UNIT_TESTS).to_pylist()
        scores = table.column(COL_AVG_TEST_SCORE).to_pylist()
        for row_id, inp, raw_tests, score in zip(ids, inputs, tests, scores):
            if str(score) == OPENCODE_PASS_SCORE:
                passing.append((row_id, inp, raw_tests))

    if len(passing) <= OPENCODE_VAL_COUNT:
        fail(f"{opencode_dir} has only {len(passing)} passing rows, need more than {OPENCODE_VAL_COUNT}")
    train_raw = passing[:-OPENCODE_VAL_COUNT]

    empty_chat_len = len(format_chat_prompt(tokenizer, ""))
    if empty_chat_len != CHAT_PROMPT_OVERHEAD:
        fail(f"expected chat prompt overhead {CHAT_PROMPT_OVERHEAD}, got {empty_chat_len}")
    max_body_tokens = MAX_PROMPT_TOKENS - CHAT_PROMPT_OVERHEAD

    problems = []
    for row_id, inp, raw_tests in train_raw:
        if not isinstance(inp, str):
            continue
        prompt = inp.strip()
        if not prompt:
            continue
        prob_id = str(row_id)
        if prob_id in eval_ids:
            fail(f"train/eval leakage detected: problem id {prob_id!r} appears in both train split and --eval-jsonl")
        if prompt in eval_prompts:
            continue
        unit_tests = parse_unit_tests_list(raw_tests)
        if unit_tests is None:
            continue
        if len(tokenizer.encode(prompt)) > max_body_tokens:
            continue
        problems.append({"id": prob_id, "prompt": prompt, "unit_tests": unit_tests})

    if not problems:
        fail(f"no OpenCodeInstruct training problems survived filtering (prompt <= {MAX_PROMPT_TOKENS} tokens)")
    return problems, len(passing), len(train_raw)


def build_sample_records(problems, results, responses, scores, stage, step, limit):
    """Format up to limit coding rollout or eval trajectories into JSON-serializable records."""
    records = []
    for prob, res, resp, sc in list(zip(problems, results, responses, scores))[:limit]:
        records.append(
            {
                "stage": stage,
                "step": int(step),
                "problem_id": prob["id"],
                "prompt": prob["prompt"],
                "response": resp,
                "code": sc["code"],
                "passed": int(sc["passed"]),
                "total": int(sc["total"]),
                "pass_frac": float(sc["pass_frac"]),
                "all_pass": bool(sc["all_pass"]),
                "exec_ok": bool(sc["exec_ok"]),
                "timed_out": bool(sc["timed_out"]),
                "reward": float(sc["reward"]),
                "finished": bool(res.finished),
                "gen_tokens": len(res.generated_ids),
            }
        )
    return records


def run_greedy_eval(
    engine,
    problems,
    tokenizer,
    max_len,
    max_new_tokens,
    stop_ids,
    stop_set,
    format_bonus,
    seed,
    stage,
    step,
    executor,
):
    """Evaluate greedy coding pass@1 and mean test-pass fraction on the held-out eval set."""
    raw_prompts = [format_chat_prompt(tokenizer, prob["prompt"]) for prob in problems]
    prompts = fit_prompts(raw_prompts, max_len)
    results = engine.generate(
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        temperature=GREEDY_TEMPERATURE,
        top_k=GREEDY_TOP_K,
        stop_tokens=stop_ids,
        seed=seed,
        python_tool_tokens=None,
        max_tool_calls=NO_TOOL_CALLS,
    )
    responses = [decode_completion(tokenizer, res, stop_set) for res in results]
    tests_list = [prob["unit_tests"] for prob in problems]
    scores = score_code_batch(
        responses,
        tests_list,
        format_bonus=format_bonus,
        timeout_s=CODE_EXEC_TIMEOUT_S,
        max_workers=MAX_EVAL_WORKERS,
        executor=executor,
    )
    n = len(scores)
    eval_pass1 = sum(int(sc["all_pass"]) for sc in scores) / n
    eval_test_frac = sum(float(sc["pass_frac"]) for sc in scores) / n
    samples = build_sample_records(problems, results, responses, scores, stage, step, MAX_SAMPLES_PER_SNAPSHOT)
    return eval_pass1, eval_test_frac, samples


def format_log_row(values):
    """Format one CSV row using RL_LOG_FORMATS, writing BLANK for omitted columns."""
    return ",".join(
        BLANK if value is None else fmt.format(value) for fmt, value in zip(RL_LOG_FORMATS.values(), values)
    )


def validate_inputs(args):
    """Validate all CLI flags, paths, tokenizer, model config, and OpenCodeInstruct splits before work."""
    positive = (
        "max_len",
        "max_new_tokens",
        "prompts_per_step",
        "group_size",
        "train_batch_size",
        "ppo_epochs",
        "steps",
        "top_k",
        "matrix_lr",
        "embedding_lr",
        "head_lr",
        "vector_lr",
        "grad_clip",
        "eval_every",
        "eval_n",
    )
    for name in positive:
        value = getattr(args, name)
        if not math.isfinite(value) or value <= ZERO:
            fail(f"--{name.replace('_', '-')} must be positive")

    non_negative = (
        "temperature",
        "format_bonus",
        "kl_coef",
        "muon_weight_decay",
        "adam_weight_decay",
        "warmup_steps",
        "cooldown_steps",
        "seed",
    )
    for name in non_negative:
        value = getattr(args, name)
        if not math.isfinite(value) or value < ZERO:
            fail(f"--{name.replace('_', '-')} must not be negative")

    if args.max_len < MIN_MAX_LEN:
        fail(f"--max-len must be at least {MIN_MAX_LEN}")
    if args.max_new_tokens > args.max_len:
        fail("--max-new-tokens must not exceed --max-len")
    if args.group_size < MIN_GROUP_SIZE:
        fail(f"--group-size must be at least {MIN_GROUP_SIZE}")
    if args.format_bonus >= REWARD_MAX:
        fail(f"--format-bonus must be strictly below {REWARD_MAX}")
    if args.warmup_steps + args.cooldown_steps > args.steps:
        fail("--warmup-steps plus --cooldown-steps must not exceed --steps")

    total_rollouts = args.prompts_per_step * args.group_size
    if total_rollouts % args.train_batch_size:
        fail(
            f"prompts_per_step * group_size ({total_rollouts}) must be divisible by "
            f"--train-batch-size ({args.train_batch_size})"
        )

    if args.attention == FLASH_BACKEND:
        if args.precision != FLASH_PRECISION:
            fail(f"--attention {FLASH_BACKEND} needs --precision {FLASH_PRECISION}")
        if args.max_len % FLASH_CONTEXT_MULTIPLE:
            fail(f"--attention {FLASH_BACKEND} needs a --max-len divisible by {FLASH_CONTEXT_MULTIPLE}")
        if jax.devices()[0].platform != GPU_PLATFORM:
            fail(f"--attention {FLASH_BACKEND} needs a GPU")

    if args.output.exists() and not args.output.is_dir():
        fail(f"{args.output} exists and is not a directory")
    if args.start.resolve() == args.output.resolve():
        fail("--output must not resolve to the same path as --start")

    if not args.opencode_dir.is_dir():
        fail(f"--opencode-dir {args.opencode_dir} is not a directory")

    start_config_path = args.start / CONFIG_FILE
    start_weights_path = args.start / WEIGHTS_FILE
    for path in (args.tokenizer, start_config_path, start_weights_path, args.eval_jsonl):
        if not path.is_file() or not path.stat().st_size:
            fail(f"{path} is missing or empty")

    try:
        tokenizer = Tokenizer(args.tokenizer)
    except LOAD_ERRORS as error:
        fail(f"{args.tokenizer} is not a readable tokenizer: {error}")
    vocab_size = len(tokenizer.tokens)
    if args.top_k > vocab_size:
        fail(f"--top-k ({args.top_k}) must not exceed vocabulary size ({vocab_size})")

    try:
        format_chat_prompt(tokenizer, "")
        stop_ids = chat_stop_token_ids(tokenizer)
    except ValueError as error:
        fail(str(error))

    try:
        started_config = json.loads(start_config_path.read_text())
    except LOAD_ERRORS as error:
        fail(f"{start_config_path} is not readable: {error}")
    if not isinstance(started_config, dict):
        fail(f"{start_config_path} must contain a JSON object")
    for name in INT_START_SETTINGS:
        value = started_config.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= INITIAL_STEP:
            fail(f"{start_config_path} must have a positive integer for {name!r}")
    for name in FLOAT_START_SETTINGS:
        value = started_config.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            fail(f"{start_config_path} must have a finite number for {name!r}")
    if float(started_config["rotary_base"]) <= MIN_ROTARY_BASE:
        fail(f"{start_config_path} rotary_base must be above {MIN_ROTARY_BASE:g}")
    if float(started_config["attention_scale"]) <= ZERO:
        fail(f"{start_config_path} attention_scale must be positive")
    if started_config["vocab_size"] != vocab_size:
        fail(f"the tokenizer has {vocab_size} tokens but {start_config_path} has {started_config['vocab_size']}")

    eval_problems = load_opencode_eval_problems(args.eval_jsonl, args.eval_n)
    eval_ids = {prob["id"] for prob in eval_problems}
    eval_prompts = {prob["prompt"] for prob in eval_problems}
    train_problems, total_passing, train_before_filter = load_opencode_train_problems(
        args.opencode_dir, tokenizer, eval_ids, eval_prompts
    )
    train_pool = ShuffledProblemPool(train_problems, args.seed)
    return (
        started_config,
        tokenizer,
        stop_ids,
        train_pool,
        eval_problems,
        len(train_problems),
        total_passing,
        train_before_filter,
    )


def parse_args():
    """Parse all required coding GRPO CLI arguments with no defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, required=True, help=f"starting model directory with {WEIGHTS_FILE} and {CONFIG_FILE}")
    parser.add_argument("--tokenizer", type=Path, required=True, help="path to tokenizer.json")
    parser.add_argument("--output", type=Path, required=True, help=f"output directory for {WEIGHTS_FILE}, {CONFIG_FILE}, {RL_LOG_FILE}, and {SAMPLES_FILE}")
    parser.add_argument("--opencode-dir", type=Path, required=True, help=f"directory with OpenCodeInstruct {OPENCODE_GLOB} parquets")
    parser.add_argument("--eval-jsonl", type=Path, required=True, help="held-out OpenCodeInstruct eval JSONL path")
    parser.add_argument("--max-len", type=int, required=True, help="maximum full sequence length for KV cache and policy updates")
    parser.add_argument("--max-new-tokens", type=int, required=True, help="maximum generated tokens per rollout")
    parser.add_argument("--prompts-per-step", type=int, required=True, help="unique coding problems sampled per RL step")
    parser.add_argument("--group-size", type=int, required=True, help="rollouts generated per prompt for group-relative advantages")
    parser.add_argument("--train-batch-size", type=int, required=True, help="microbatch rows per policy forward/backward pass")
    parser.add_argument("--ppo-epochs", type=int, required=True, help="policy optimization epochs per rollout batch")
    parser.add_argument("--steps", type=int, required=True, help="total RL rollout-and-update steps")
    parser.add_argument("--temperature", type=float, required=True, help="rollout sampling temperature")
    parser.add_argument("--top-k", type=int, required=True, help="rollout top-k sampling cutoff")
    parser.add_argument("--format-bonus", type=float, required=True, help="credit in [0, 1) when runnable code defines a function or class")
    parser.add_argument("--kl-coef", type=float, required=True, help="Schulman k3 KL penalty weight toward starting reference policy")
    parser.add_argument("--precision", choices=PRECISIONS, required=True, help="compute precision")
    parser.add_argument("--attention", choices=ATTENTION_BACKENDS, required=True, help="attention backend")
    parser.add_argument("--block-memory", choices=BLOCK_MEMORY, required=True, help="keep block activations or recompute in backward")
    parser.add_argument("--matrix-lr", type=float, required=True, help="Muon learning rate for transformer block matrices")
    parser.add_argument("--embedding-lr", type=float, required=True, help="Adam learning rate for input embeddings")
    parser.add_argument("--head-lr", type=float, required=True, help="Adam learning rate for output head and bias")
    parser.add_argument("--vector-lr", type=float, required=True, help="Adam learning rate for 1D gains and biases")
    parser.add_argument("--muon-weight-decay", type=float, required=True, help="cautious weight decay for Muon matrices")
    parser.add_argument("--adam-weight-decay", type=float, required=True, help="cautious weight decay for 2D Adam token tables")
    parser.add_argument("--grad-clip", type=float, required=True, help="global gradient L2 norm clip ceiling")
    parser.add_argument("--warmup-steps", type=int, required=True, help="linear LR warmup steps")
    parser.add_argument("--cooldown-steps", type=int, required=True, help="linear LR cooldown steps")
    parser.add_argument("--eval-every", type=int, required=True, help="steps between held-out greedy evaluations")
    parser.add_argument("--eval-n", type=int, required=True, help="held-out coding problems evaluated per check")
    parser.add_argument("--seed", type=int, required=True, help="base random seed for problem sampling and rollouts")
    return parser.parse_args()


def main():
    """Run verifiable Python coding GRPO with parallel unit-test rewards, periodic eval, and artifact saving."""
    args = parse_args()
    (
        started_config,
        tokenizer,
        stop_ids,
        train_pool,
        eval_problems,
        train_pool_size,
        total_passing,
        train_before_filter,
    ) = validate_inputs(args)
    stop_set = frozenset(stop_ids)

    num_layers = started_config["num_layers"]
    num_heads = started_config["num_heads"]
    width = started_config["width"]
    num_streams = started_config.get("residual_streams", DEFAULT_STREAMS)
    engram_slots = started_config.get("engram_slots", DEFAULT_ENGRAM_SLOTS)
    mtp_tokens = started_config.get("mtp_tokens", DEFAULT_MTP_TOKENS)
    engram_canon = build_engram_canon_map(tokenizer) if engram_slots > 0 else None
    vocab_size = started_config["vocab_size"]
    rotary_base = float(started_config["rotary_base"])
    attention_scale = float(started_config["attention_scale"])
    context_len = max(started_config["context_len"], args.max_len)

    try:
        expected_weights = jax.eval_shape(
            lambda: flatten(
                init(jax.random.key(SHAPE_SEED), vocab_size, num_layers, width, num_streams, engram_slots, mtp_tokens)
            )
        )
    except ValueError as error:
        fail(f"the model rejected these settings: {error}")

    weights = load_start_weights(args.start / WEIGHTS_FILE, expected_weights)
    num_params = sum(weight.size for weight in weights.values())
    dtype = PRECISIONS[args.precision]
    forward_fn = FORWARD_FNS[args.block_memory]
    use_kl = args.kl_coef > ZERO
    ref_weights = make_ref_weights(weights, dtype) if use_kl else None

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
        "rotary_base": rotary_base,
        "attention_scale": attention_scale,
        "context_len": context_len,
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "train_pool_size": train_pool_size,
    }

    total_rollouts = args.prompts_per_step * args.group_size
    num_micro = total_rollouts // args.train_batch_size
    seq_len = args.max_len
    rollout_batch_size = min(total_rollouts, MAX_ROLLOUT_BATCH_SIZE)

    grpo_step, muon_names = make_grpo_step_fn(
        weights=weights,
        num_heads=num_heads,
        dtype=dtype,
        attention=args.attention,
        rotary_base=rotary_base,
        attention_scale=attention_scale,
        forward_fn=forward_fn,
        kl_coef=args.kl_coef,
        matrix_lr=args.matrix_lr,
        embedding_lr=args.embedding_lr,
        head_lr=args.head_lr,
        vector_lr=args.vector_lr,
        muon_weight_decay=args.muon_weight_decay,
        adam_weight_decay=args.adam_weight_decay,
        grad_clip=args.grad_clip,
        engram_canon=engram_canon,
    )
    state = {
        name: jnp.zeros_like(weight) if name in muon_names else (jnp.zeros_like(weight), jnp.zeros_like(weight))
        for name, weight in weights.items()
    }
    batch_logprobs = make_logprobs_fn(num_heads, dtype, args.attention, rotary_base, attention_scale, engram_canon)

    sample_xs = jnp.zeros((num_micro, args.train_batch_size, seq_len), dtype=INDEX_TYPE)
    sample_ys = jnp.zeros((num_micro, args.train_batch_size, seq_len), dtype=INDEX_TYPE)
    sample_ms = jnp.zeros((num_micro, args.train_batch_size, seq_len), dtype=MASK_COMPUTE_TYPE)
    sample_advs = jnp.zeros((num_micro, args.train_batch_size), dtype=SCALAR_TYPE)
    sample_lps = jnp.zeros((num_micro, args.train_batch_size, seq_len), dtype=SCALAR_TYPE)
    try:
        # Compile training and logprob executables up front without donating weights.
        compiled_step = grpo_step.lower(
            weights,
            state,
            sample_xs,
            sample_ys,
            sample_ms,
            sample_advs,
            sample_lps,
            sample_lps,
            STEP_TYPE(FIRST_STEP),
            SCALAR_TYPE(MAX_CLIP_SCALE),
        ).compile()
        compiled_old_lps = batch_logprobs.lower(weights, sample_xs, sample_ys).compile()
        compiled_ref_lps = batch_logprobs.lower(ref_weights, sample_xs, sample_ys).compile() if use_kl else None
    except (ValueError, NotImplementedError) as error:
        fail(f"the model rejected these settings: {error}")

    try:
        engine = KVCacheEngine(
            params=unflatten(weights),
            config=config,
            dtype=dtype,
            backend=args.attention,
            max_len=args.max_len,
            batch_size=rollout_batch_size,
            tokenizer=tokenizer,
        )
    except ValueError as error:
        fail(f"failed to initialize inference engine: {error}")

    print(
        f"{num_params} parameters, opencode train={train_pool_size} (from {train_before_filter}/{total_passing} passing), "
        f"eval={len(eval_problems)}, rollouts/step={total_rollouts} ({args.prompts_per_step}x{args.group_size}), "
        f"microbatches={num_micro}x{args.train_batch_size}, steps={args.steps}, kl={args.kl_coef}",
        file=sys.stderr,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / CONFIG_FILE).write_text(json.dumps(config, indent=CONFIG_INDENT) + "\n")

    mid_step = args.steps // MIDPOINT_DIVISOR
    snapshots = []
    best_eval_pass1 = -ONE
    best_eval_test_frac = -ONE
    best_eval_step = INITIAL_STEP
    final_eval_pass1 = ZERO
    final_eval_test_frac = ZERO
    opt_step = INITIAL_STEP
    total_seconds = ZERO

    mp_context = multiprocessing.get_context(POOL_START_METHOD)
    eval_workers = min(MAX_EVAL_WORKERS, max(total_rollouts, len(eval_problems)))
    with (
        concurrent.futures.ProcessPoolExecutor(max_workers=eval_workers, mp_context=mp_context) as eval_pool,
        open(args.output / RL_LOG_FILE, "w") as log,
    ):
        print(",".join(RL_LOG_FORMATS), file=log, flush=True)

        eval_started = time.perf_counter()
        eval_pass1, eval_test_frac, start_samples = run_greedy_eval(
            engine=engine,
            problems=eval_problems,
            tokenizer=tokenizer,
            max_len=args.max_len,
            max_new_tokens=args.max_new_tokens,
            stop_ids=stop_ids,
            stop_set=stop_set,
            format_bonus=args.format_bonus,
            seed=args.seed,
            stage=STAGE_START,
            step=INITIAL_STEP,
            executor=eval_pool,
        )
        total_seconds += time.perf_counter() - eval_started
        best_eval_pass1 = eval_pass1
        best_eval_test_frac = eval_test_frac
        best_eval_step = INITIAL_STEP
        final_eval_pass1 = eval_pass1
        final_eval_test_frac = eval_test_frac
        snapshots.append(
            {
                "stage": STAGE_START,
                "step": INITIAL_STEP,
                "eval_pass1": eval_pass1,
                "eval_test_frac": eval_test_frac,
                "samples": start_samples,
            }
        )

        step0_row = (
            INITIAL_STEP,
            total_seconds,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            eval_pass1,
            eval_test_frac,
        )
        print(format_log_row(step0_row), file=log, flush=True)
        print(
            f"step 0 eval_pass1={eval_pass1:.4f} eval_test_frac={eval_test_frac:.4f} ({total_seconds:.1f}s)",
            file=sys.stderr,
        )

        mid_captured = False
        for step in range(FIRST_STEP, args.steps + 1):
            step_started = time.perf_counter()
            problems = train_pool.draw(args.prompts_per_step)
            formatted = fit_prompts([format_chat_prompt(tokenizer, prob["prompt"]) for prob in problems], args.max_len)
            expanded_prompts = []
            expanded_problems = []
            for prob, prompt_ids in zip(problems, formatted):
                for _ in range(args.group_size):
                    expanded_prompts.append(prompt_ids)
                    expanded_problems.append(prob)

            rollout_seed = args.seed + step * SEED_STRIDE
            results = engine.generate(
                prompts=expanded_prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                stop_tokens=stop_ids,
                seed=rollout_seed,
                python_tool_tokens=None,
                max_tool_calls=NO_TOOL_CALLS,
            )

            responses = [decode_completion(tokenizer, res, stop_set) for res in results]
            tests_list = [prob["unit_tests"] for prob in expanded_problems]
            scores = score_code_batch(
                responses,
                tests_list,
                format_bonus=args.format_bonus,
                timeout_s=CODE_EXEC_TIMEOUT_S,
                max_workers=MAX_EVAL_WORKERS,
                executor=eval_pool,
            )
            rewards = [sc["reward"] for sc in scores]
            advantages, active_group_frac = compute_group_advantages(rewards, args.group_size)

            mean_reward = float(np.mean(rewards))
            train_pass1 = sum(int(sc["all_pass"]) for sc in scores) / total_rollouts
            train_test_frac = sum(float(sc["pass_frac"]) for sc in scores) / total_rollouts
            exec_ok_rate = sum(int(sc["exec_ok"]) for sc in scores) / total_rollouts
            timeout_rate = sum(int(sc["timed_out"]) for sc in scores) / total_rollouts
            mean_gen_len = sum(len(res.generated_ids) for res in results) / total_rollouts
            scale = lr_scale(step, args.steps, args.warmup_steps, args.cooldown_steps)

            x_np, y_np, m_np, adv_np = pack_rollouts(expanded_prompts, results, advantages, seq_len)
            active_tokens = float(np.sum(m_np))
            skip_update = (active_group_frac == ZERO and not use_kl) or active_tokens == ZERO

            if skip_update:
                pg_loss_val, kl_val, grad_norm_val, clip_frac_val = ZERO, ZERO, ZERO, ZERO
            else:
                xs = jnp.asarray(x_np.reshape(num_micro, args.train_batch_size, seq_len))
                ys = jnp.asarray(y_np.reshape(num_micro, args.train_batch_size, seq_len))
                ms = jnp.asarray(m_np.reshape(num_micro, args.train_batch_size, seq_len))
                advs = jnp.asarray(adv_np.reshape(num_micro, args.train_batch_size))
                old_lps = compiled_old_lps(weights, xs, ys)
                ref_lps = compiled_ref_lps(ref_weights, xs, ys) if use_kl else old_lps

                epoch_pg, epoch_kl, epoch_gn, epoch_cf = [], [], [], []
                for _ in range(args.ppo_epochs):
                    opt_step += 1
                    weights, state, pg_loss, kl, grad_norm, clip_frac = compiled_step(
                        weights,
                        state,
                        xs,
                        ys,
                        ms,
                        advs,
                        old_lps,
                        ref_lps,
                        STEP_TYPE(opt_step),
                        SCALAR_TYPE(scale),
                    )
                    epoch_pg.append(float(pg_loss))
                    epoch_kl.append(float(kl))
                    epoch_gn.append(float(grad_norm))
                    epoch_cf.append(float(clip_frac))

                pg_loss_val = sum(epoch_pg) / len(epoch_pg)
                kl_val = sum(epoch_kl) / len(epoch_kl)
                grad_norm_val = max(epoch_gn)
                clip_frac_val = sum(epoch_cf) / len(epoch_cf)
                for label, val in (("pg_loss", pg_loss_val), ("kl", kl_val), ("grad_norm", grad_norm_val)):
                    if not math.isfinite(val):
                        fail(f"{label} became {val} at step {step}")
                engine.update_params(unflatten(weights))

            do_eval = step % args.eval_every == 0 or step == args.steps
            eval_pass1 = None
            eval_test_frac = None
            if do_eval:
                eval_stage = STAGE_END if step == args.steps else STAGE_MID
                eval_pass1, eval_test_frac, eval_samples = run_greedy_eval(
                    engine=engine,
                    problems=eval_problems,
                    tokenizer=tokenizer,
                    max_len=args.max_len,
                    max_new_tokens=args.max_new_tokens,
                    stop_ids=stop_ids,
                    stop_set=stop_set,
                    format_bonus=args.format_bonus,
                    seed=args.seed,
                    stage=eval_stage,
                    step=step,
                    executor=eval_pool,
                )
                if (eval_pass1, eval_test_frac) > (best_eval_pass1, best_eval_test_frac):
                    best_eval_pass1 = eval_pass1
                    best_eval_test_frac = eval_test_frac
                    best_eval_step = step
                if step == args.steps:
                    final_eval_pass1 = eval_pass1
                    final_eval_test_frac = eval_test_frac
                    snapshots.append(
                        {
                            "stage": STAGE_END,
                            "step": step,
                            "eval_pass1": eval_pass1,
                            "eval_test_frac": eval_test_frac,
                            "samples": eval_samples,
                        }
                    )
                elif not mid_captured and step >= mid_step and mid_step > INITIAL_STEP:
                    mid_captured = True
                    snapshots.append(
                        {
                            "stage": STAGE_MID,
                            "step": step,
                            "eval_pass1": eval_pass1,
                            "eval_test_frac": eval_test_frac,
                            "samples": eval_samples,
                        }
                    )
            elif not mid_captured and step == mid_step and INITIAL_STEP < mid_step < args.steps:
                mid_captured = True
                mid_samples = build_sample_records(
                    expanded_problems, results, responses, scores, STAGE_MID, step, MAX_SAMPLES_PER_SNAPSHOT
                )
                snapshots.append(
                    {
                        "stage": STAGE_MID,
                        "step": step,
                        "eval_pass1": None,
                        "eval_test_frac": None,
                        "samples": mid_samples,
                    }
                )

            total_seconds += time.perf_counter() - step_started
            row = (
                step,
                total_seconds,
                mean_reward,
                train_pass1,
                train_test_frac,
                exec_ok_rate,
                timeout_rate,
                active_group_frac,
                mean_gen_len,
                pg_loss_val,
                kl_val,
                grad_norm_val,
                clip_frac_val,
                scale,
                eval_pass1,
                eval_test_frac,
            )
            print(format_log_row(row), file=log, flush=True)
            status = " [skip zero-var]" if skip_update else ""
            eval_msg = (
                f" | eval_pass1={eval_pass1:.4f} eval_test_frac={eval_test_frac:.4f}"
                if eval_pass1 is not None
                else ""
            )
            print(
                f"step {step}/{args.steps} r={mean_reward:.4f} pass1={train_pass1:.4f} "
                f"tfrac={train_test_frac:.4f} exec_ok={exec_ok_rate:.2f} active={active_group_frac:.2f} "
                f"len={mean_gen_len:.1f} pg={pg_loss_val:.4f} kl={kl_val:.4f} gn={grad_norm_val:.4f}"
                f"{status}{eval_msg} ({total_seconds:.1f}s)",
                file=sys.stderr,
            )

    save(args.output / WEIGHTS_FILE, unflatten(weights))
    samples_payload = {
        "opencode_dir": str(args.opencode_dir),
        "eval_jsonl": str(args.eval_jsonl),
        "train_pool_size": train_pool_size,
        "eval_size": len(eval_problems),
        "best_eval_pass1": best_eval_pass1,
        "best_eval_test_frac": best_eval_test_frac,
        "best_eval_step": best_eval_step,
        "final_eval_pass1": final_eval_pass1,
        "final_eval_test_frac": final_eval_test_frac,
        "snapshots": snapshots,
    }
    (args.output / SAMPLES_FILE).write_text(json.dumps(samples_payload, indent=CONFIG_INDENT, ensure_ascii=False) + "\n")
    print(
        f"done: best_eval_pass1={best_eval_pass1:.4f} (test_frac={best_eval_test_frac:.4f}, step {best_eval_step}), "
        f"final_eval_pass1={final_eval_pass1:.4f}, saved to {args.output}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
