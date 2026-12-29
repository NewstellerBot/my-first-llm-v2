"""Post-train the model with Group Relative Policy Optimization (GRPO) on Python-tool math and GSM8K."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from bpe import Tokenizer
from hard_math_env import VALID_LEVELS as HARD_VALID_LEVELS, generate_hard_math_problems
from infer import (
    GREEDY_TEMPERATURE,
    KVCacheEngine,
    PAD_TOKEN_ID,
    python_tool_token_ids,
)
from math_env import (
    REWARD_CORRECT,
    VALID_LEVELS,
    chat_stop_token_ids,
    format_chat_prompt,
    generate_math_problems,
    load_gsm8k_problems,
    score_math_response,
)
from model import (
    ATTENTION_BACKENDS,
    BLOCK_MEMORY,
    BLOCK_PREFIX,
    DEFAULT_ENGRAM_SLOTS,
    DEFAULT_MTP_TOKENS,
    DEFAULT_STREAMS,
    ENGRAM_PREFIX,
    ENGRAM_TABLE_SUFFIX,
    MHC_TAG,
    MTP_PREFIX,
    NORM_PRECISION,
    build_engram_canon_map,
    flatten,
    forward,
    init,
    save,
    unflatten,
)
from optim import adam, muon
from sft import (
    FIRST_STEP,
    FORWARD_FNS,
    LOAD_ERRORS,
    MASK_COMPUTE_TYPE,
    MAX_CLIP_SCALE,
    MIN_MASK_TOKENS,
    MIN_ROTARY_BASE,
    SHAPE_SEED,
    ZERO,
    load_start_weights,
)
from train import (
    BLANK,
    CONFIG_FILE,
    CONFIG_INDENT,
    EMBEDDING,
    FLASH_BACKEND,
    FLASH_CONTEXT_MULTIPLE,
    FLASH_PRECISION,
    GPU_PLATFORM,
    GRAD_CLIP_EPS,
    HEAD,
    HEAD_BIAS,
    INDEX_TYPE,
    MATRIX_DIMS,
    NO_WEIGHT_DECAY,
    PRECISIONS,
    SCALAR_TYPE,
    STEP_TYPE,
    VECTOR_DIMS,
    WEIGHTS_FILE,
    fail,
    lr_scale,
)

# Supported RL task modes and optional-path sentinel.
TASK_ARITHMETIC = "arithmetic"
TASK_GSM8K = "gsm8k"
TASK_MIXED = "mixed"
TASK_HARD_MATH = "hard_math"
TASK_ALL_MATH = "all_math"
TASKS = (TASK_ARITHMETIC, TASK_GSM8K, TASK_MIXED, TASK_HARD_MATH, TASK_ALL_MATH)
NONE_SENTINEL = "none"
LEVEL_SEP = ","
# Held-out math eval seeds (must never overlap training seeds) and per-step seed strides.
PYMATH_EVAL_SEED = 99999
HARD_MATH_EVAL_SEED = 88888
SEED_STRIDE = 1000
PROBLEM_SEED_STRIDE = 1
# Sequence, batching, group, and greedy-evaluation limits.
MIXED_TASK_DIVISOR = 2
ALL_MATH_DIVISOR = 4
MIN_GROUP_SIZE = 2
MIN_MAX_LEN = 16
MIN_GEN_TOKENS = 1
PROMPT_SUFFIX_TOKENS = 2
MAX_ROLLOUT_BATCH_SIZE = 64
GREEDY_TOP_K = 1
SHIFT_ONE = 1
INITIAL_STEP = 0
MIDPOINT_DIVISOR = 2
NO_TOOL_CALLS = 0
MASK_PROMPT = 0
# GRPO advantage normalization, PPO clipping, and Schulman k3 KL stability bounds.
ADV_STD_FLOOR = 1e-6
ADV_EPS = 1e-4
ADV_CLIP = 3.0
CLIP_EPS = 0.2
LOG_RATIO_CLIP = 10.0
ONE = 1.0
DONATED_STATE_ARGS = (0, 1)
# Required starting config keys for architecture and inference compatibility.
INT_START_SETTINGS = ("num_layers", "num_heads", "width", "vocab_size", "context_len")
FLOAT_START_SETTINGS = ("rotary_base", "attention_scale")
# Output artifacts, snapshot tags, and CSV log schema.
RL_LOG_FILE = "rl_log.csv"
SAMPLES_FILE = "samples.json"
MAX_SAMPLES_PER_SNAPSHOT = 4
STAGE_START = "start"
STAGE_MID = "mid"
STAGE_END = "end"
RL_LOG_FORMATS = {
    "step": "{}",
    "seconds": "{:.1f}",
    "mean_reward": "{:.4f}",
    "train_acc": "{:.4f}",
    "tool_rate": "{:.4f}",
    "tool_ok_rate": "{:.4f}",
    "active_groups": "{:.4f}",
    "mean_gen_len": "{:.1f}",
    "pg_loss": "{:.4f}",
    "kl": "{:.4f}",
    "grad_norm": "{:.4f}",
    "clip_frac": "{:.4f}",
    "lr_scale": "{:.4f}",
    "eval_acc": "{:.4f}",
    "eval_tool_rate": "{:.4f}",
    "eval_tool_ok_rate": "{:.4f}",
}


def parse_levels(raw, valid_levels=VALID_LEVELS):
    """Parse a comma-separated difficulty list into a validated tuple of unique levels."""
    parts = [part.strip() for part in raw.split(LEVEL_SEP) if part.strip()]
    if not parts:
        fail("--levels must contain at least one level")
    levels = []
    seen = set()
    for part in parts:
        try:
            level = int(part)
        except ValueError:
            fail(f"--levels contains non-integer value {part!r}")
        if level not in valid_levels:
            fail(f"--levels value {level} is not in {valid_levels}")
        if level in seen:
            fail(f"--levels contains duplicate level {level}")
        seen.add(level)
        levels.append(level)
    return tuple(levels)


def fit_prompts(prompt_list, max_len):
    """Trim any overlong chat prompt before <|user_end|><|assistant_start|> so generation has room."""
    limit = max_len - MIN_GEN_TOKENS
    fitted = []
    for ids in prompt_list:
        if len(ids) <= limit:
            fitted.append(ids)
        else:
            keep_prefix = max(MIN_GEN_TOKENS, limit - PROMPT_SUFFIX_TOKENS)
            fitted.append(ids[:keep_prefix] + ids[-PROMPT_SUFFIX_TOKENS:])
    return fitted


def compute_group_advantages(rewards, group_size):
    """Center rewards within each prompt group (Dr.GRPO, no std amplification), zeroing flat groups."""
    total = len(rewards)
    if total == 0 or total % group_size != 0:
        raise ValueError(f"rewards length {total} must be a positive multiple of group_size {group_size}")
    num_groups = total // group_size
    arr = np.asarray(rewards, dtype=SCALAR_TYPE).reshape(num_groups, group_size)
    adv = np.zeros_like(arr, dtype=SCALAR_TYPE)
    active_groups = 0
    for idx in range(num_groups):
        group_r = arr[idx]
        if float(np.std(group_r)) >= ADV_STD_FLOOR:
            mean_r = float(np.mean(group_r))
            adv[idx] = np.clip(group_r - mean_r, -ADV_CLIP, ADV_CLIP)
            active_groups += 1
    return adv.reshape(total), active_groups / num_groups


def pack_rollouts(prompts, results, advantages, max_len):
    """Pack prompts, rollouts, loss masks, and advantages into static (N, max_len) training arrays."""
    count = len(prompts)
    if len(results) != count or len(advantages) != count:
        raise ValueError("prompts, results, and advantages must have equal length")
    x = np.full((count, max_len), PAD_TOKEN_ID, dtype=INDEX_TYPE)
    y = np.full((count, max_len), PAD_TOKEN_ID, dtype=INDEX_TYPE)
    m = np.zeros((count, max_len), dtype=MASK_COMPUTE_TYPE)
    adv = np.asarray(advantages, dtype=SCALAR_TYPE)
    for idx, (prompt, res) in enumerate(zip(prompts, results)):
        if len(res.generated_ids) != len(res.generated_mask):
            raise ValueError(f"rollout {idx} generated_ids and generated_mask lengths differ")
        seq = prompt + res.generated_ids
        full_mask = [MASK_PROMPT] * len(prompt) + res.generated_mask
        seq_x = seq[:max_len]
        seq_y = seq[SHIFT_ONE : max_len + SHIFT_ONE]
        seq_m = full_mask[SHIFT_ONE : max_len + SHIFT_ONE]
        x[idx, : len(seq_x)] = seq_x
        y[idx, : len(seq_y)] = seq_y
        m[idx, : len(seq_m)] = seq_m
    return x, y, m, adv


def make_ref_weights(weights, dtype):
    """Build a non-aliased frozen copy of weights with 2D matrices in dtype and 1D params in float32."""
    return {
        name: jnp.array(weight, dtype=dtype if weight.ndim == MATRIX_DIMS else NORM_PRECISION, copy=True)
        for name, weight in weights.items()
    }


def token_logprobs(weights, x, y, num_heads, dtype, attention, rotary_base, attention_scale, forward_fn, engram_canon=None):
    """Return per-position next-token log-probabilities log p(y | x) in float32."""
    scores = forward_fn(unflatten(weights), x, num_heads, dtype, attention, rotary_base, attention_scale, engram_canon)
    target = jnp.take_along_axis(scores, y[..., None], axis=-1)[..., 0]
    return target - jax.nn.logsumexp(scores, axis=-1)


def make_logprobs_fn(num_heads, dtype, attention, rotary_base, attention_scale, engram_canon=None):
    """Build a JIT-compiled microbatch scanner computing next-token log-probabilities."""
    @jax.jit
    def batch_logprobs(weights, xs, ys):
        """Scan over microbatches of (x, y) and return stacked float32 log-probabilities."""
        def scan_step(_, pair):
            x, y = pair
            return None, token_logprobs(weights, x, y, num_heads, dtype, attention, rotary_base, attention_scale, forward, engram_canon)

        _, lps = jax.lax.scan(scan_step, None, (xs, ys))
        return lps

    return batch_logprobs


def make_grpo_loss_fn(num_heads, dtype, attention, rotary_base, attention_scale, forward_fn, kl_coef, engram_canon=None):
    """Build the per-microbatch GRPO clipped surrogate plus optional Schulman k3 KL loss function."""
    use_kl = kl_coef > ZERO
    kl_weight = SCALAR_TYPE(kl_coef)
    clip_low = SCALAR_TYPE(ONE - CLIP_EPS)
    clip_high = SCALAR_TYPE(ONE + CLIP_EPS)

    def microbatch_loss(weights, x, y, m, adv, old_lp, ref_lp):
        """Sum masked GRPO surrogate and KL losses over one microbatch and return diagnostic totals."""
        cur_lp = token_logprobs(weights, x, y, num_heads, dtype, attention, rotary_base, attention_scale, forward_fn, engram_canon)
        log_ratio = jnp.clip(cur_lp - old_lp, -LOG_RATIO_CLIP, LOG_RATIO_CLIP)
        ratio = jnp.exp(log_ratio)
        adv_2d = adv[:, None]
        unclipped = ratio * adv_2d
        clipped = jnp.clip(ratio, clip_low, clip_high) * adv_2d
        pg_loss = -jnp.minimum(unclipped, clipped)
        is_clipped = ((adv_2d > ZERO) & (ratio > clip_high)) | ((adv_2d < ZERO) & (ratio < clip_low))
        if use_kl:
            ref_diff = jnp.clip(ref_lp - cur_lp, -LOG_RATIO_CLIP, LOG_RATIO_CLIP)
            kl = jnp.exp(ref_diff) - ref_diff - ONE
        else:
            kl = jnp.zeros_like(pg_loss)
        seq_tokens = jnp.sum(m, axis=-1)
        has_tokens = (seq_tokens > ZERO).astype(SCALAR_TYPE)
        seq_denom = jnp.maximum(seq_tokens, SCALAR_TYPE(MIN_MASK_TOKENS))
        pg_sum = jnp.sum((jnp.sum(pg_loss * m, axis=-1) / seq_denom) * has_tokens)
        kl_sum = jnp.sum((jnp.sum(kl * m, axis=-1) / seq_denom) * has_tokens)
        seq_count = jnp.sum(has_tokens)
        clip_sum = jnp.sum((jnp.sum(is_clipped.astype(SCALAR_TYPE) * m, axis=-1) / seq_denom) * has_tokens)
        total_loss = pg_sum + kl_weight * kl_sum
        return total_loss, (pg_sum, kl_sum, seq_count, clip_sum)

    return microbatch_loss


def build_optimizer_routing(weights, matrix_lr, embedding_lr, head_lr, vector_lr, adam_weight_decay):
    """Partition flattened weights into Muon matrices and Adam parameter learning rates and decays."""
    table_rates = {EMBEDDING: embedding_lr, HEAD: head_lr, HEAD_BIAS: head_lr}
    muon_names = set()
    adam_rates = {}
    adam_decays = {}
    muon_prefixes = (BLOCK_PREFIX, ENGRAM_PREFIX, MTP_PREFIX)
    for name, weight in weights.items():
        if name.startswith(muon_prefixes) and MHC_TAG not in name and weight.ndim == MATRIX_DIMS:
            muon_names.add(name)
            continue
        if name in table_rates:
            adam_rates[name] = table_rates[name]
        elif (name.startswith(ENGRAM_PREFIX) and name.endswith(ENGRAM_TABLE_SUFFIX)) or MHC_TAG in name or weight.ndim == VECTOR_DIMS:
            adam_rates[name] = vector_lr
        else:
            raise ValueError(f"no learning rate is set for {name}")
        if (name.startswith(ENGRAM_PREFIX) and name.endswith(ENGRAM_TABLE_SUFFIX)) or MHC_TAG in name or weight.ndim == VECTOR_DIMS:
            adam_decays[name] = NO_WEIGHT_DECAY
        elif weight.ndim == MATRIX_DIMS:
            adam_decays[name] = adam_weight_decay
        else:
            raise ValueError(f"no weight decay is set for {name}")
    return muon_names, adam_rates, adam_decays


def make_grpo_step_fn(
    weights,
    num_heads,
    dtype,
    attention,
    rotary_base,
    attention_scale,
    forward_fn,
    kl_coef,
    matrix_lr,
    embedding_lr,
    head_lr,
    vector_lr,
    muon_weight_decay,
    adam_weight_decay,
    grad_clip,
    engram_canon=None,
):
    """Build a JIT-compiled GRPO update step using lax.scan microbatching and donated state."""
    muon_names, adam_rates, adam_decays = build_optimizer_routing(
        weights, matrix_lr, embedding_lr, head_lr, vector_lr, adam_weight_decay
    )
    loss_fn = make_grpo_loss_fn(num_heads, dtype, attention, rotary_base, attention_scale, forward_fn, kl_coef, engram_canon)
    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    @jax.jit(donate_argnums=DONATED_STATE_ARGS)
    def grpo_step(cur_weights, state, xs, ys, ms, advs, old_lps, ref_lps, opt_step, scale):
        """Accumulate exact token-weighted GRPO gradients, clip globally, and step Muon plus Adam."""
        def accumulate_step(carry, micro):
            grad_sum, pg_sum, kl_sum, mask_sum, clip_sum = carry
            x, y, m, adv, old_lp, ref_lp = micro
            (_, (b_pg, b_kl, b_mask, b_clip)), b_grads = grad_fn(cur_weights, x, y, m, adv, old_lp, ref_lp)
            next_grads = jax.tree.map(jnp.add, grad_sum, b_grads)
            return (next_grads, pg_sum + b_pg, kl_sum + b_kl, mask_sum + b_mask, clip_sum + b_clip), None

        zero_grads = jax.tree.map(jnp.zeros_like, cur_weights)
        init_carry = (zero_grads, SCALAR_TYPE(ZERO), SCALAR_TYPE(ZERO), SCALAR_TYPE(ZERO), SCALAR_TYPE(ZERO))
        (grad_sum, pg_sum, kl_sum, mask_sum, clip_sum), _ = jax.lax.scan(
            accumulate_step, init_carry, (xs, ys, ms, advs, old_lps, ref_lps)
        )
        denom = jnp.maximum(mask_sum, SCALAR_TYPE(MIN_MASK_TOKENS))
        grads = jax.tree.map(lambda grad: grad / denom, grad_sum)
        pg_loss_mean = pg_sum / denom
        kl_mean = kl_sum / denom
        clip_frac = clip_sum / denom
        grad_norm = jnp.sqrt(sum(jnp.sum(jnp.square(grad)) for grad in grads.values()))
        clip = jnp.minimum(MAX_CLIP_SCALE, grad_clip / (grad_norm + GRAD_CLIP_EPS))
        new_weights, new_state = {}, {}
        for name, weight in cur_weights.items():
            grad = grads[name] * clip
            if name in muon_names:
                new_weights[name], new_state[name] = muon(
                    weight, grad, state[name], scale * matrix_lr, muon_weight_decay, dtype
                )
            else:
                mean, variance = state[name]
                stepped, mean, variance = adam(
                    weight, grad, mean, variance, opt_step, scale * adam_rates[name], adam_decays[name]
                )
                new_weights[name], new_state[name] = stepped, (mean, variance)
        return new_weights, new_state, pg_loss_mean, kl_mean, grad_norm, clip_frac

    return grpo_step, muon_names


class ShuffledProblemPool:
    """Deterministic epoch-shuffled cyclic sampler over a fixed list of problems."""

    def __init__(self, problems, seed):
        """Initialize the problem pool and shuffle the first epoch."""
        if not problems:
            raise ValueError("problem pool must be non-empty")
        self.problems = list(problems)
        self.seed = int(seed)
        self.epoch = INITIAL_STEP
        self.cursor = INITIAL_STEP
        self.order = self._make_order(self.epoch)

    def _make_order(self, epoch):
        """Generate a deterministic permutation for the given epoch index."""
        perm = np.arange(len(self.problems))
        np.random.default_rng(self.seed + epoch).shuffle(perm)
        return perm

    def draw(self, count):
        """Return the next count problems, reshuffling cleanly at epoch boundaries."""
        picked = []
        while len(picked) < count:
            if self.cursor >= len(self.order):
                self.epoch += 1
                self.cursor = INITIAL_STEP
                self.order = self._make_order(self.epoch)
            picked.append(self.problems[int(self.order[self.cursor])])
            self.cursor += 1
        return picked


def draw_step_problems(step, task, prompts_per_step, seed, levels, gsm8k_pool):
    """Draw the prompt batch for RL step s according to task (arithmetic, gsm8k, mixed, hard_math, or all_math)."""
    if task == TASK_GSM8K:
        return gsm8k_pool.draw(prompts_per_step)
    if task == TASK_HARD_MATH:
        offset = ((step - FIRST_STEP) * prompts_per_step) % len(levels)
        rotated_levels = levels[offset:] + levels[:offset]
        problem_seed = seed + step * PROBLEM_SEED_STRIDE
        return generate_hard_math_problems(prompts_per_step, problem_seed, rotated_levels)
    if task == TASK_ALL_MATH:
        quarter = prompts_per_step // ALL_MATH_DIVISOR
        problem_seed = seed + step * PROBLEM_SEED_STRIDE
        arith_off = ((step - FIRST_STEP) * quarter) % len(levels)
        hard_off = ((step - FIRST_STEP) * quarter) % len(HARD_VALID_LEVELS)
        arith_probs = generate_math_problems(quarter, problem_seed, levels[arith_off:] + levels[:arith_off])
        hard_probs = generate_hard_math_problems(
            quarter, problem_seed, HARD_VALID_LEVELS[hard_off:] + HARD_VALID_LEVELS[:hard_off]
        )
        gsm8k_probs = gsm8k_pool.draw(prompts_per_step - MIXED_TASK_DIVISOR * quarter)
        return arith_probs + hard_probs + gsm8k_probs
    arith_count = prompts_per_step if task == TASK_ARITHMETIC else prompts_per_step // MIXED_TASK_DIVISOR
    offset = ((step - FIRST_STEP) * arith_count) % len(levels)
    rotated_levels = levels[offset:] + levels[:offset]
    problem_seed = seed + step * PROBLEM_SEED_STRIDE
    arith_problems = generate_math_problems(arith_count, problem_seed, rotated_levels)
    if task == TASK_ARITHMETIC:
        return arith_problems
    gsm8k_problems = gsm8k_pool.draw(prompts_per_step - arith_count)
    return arith_problems + gsm8k_problems


def build_sample_records(problems, results, scores, tokenizer, stage, step, limit):
    """Format up to limit rollout or eval trajectories into JSON-serializable sample records."""
    records = []
    for prob, res, sc in list(zip(problems, results, scores))[:limit]:
        records.append(
            {
                "stage": stage,
                "step": int(step),
                "problem_id": prob["id"],
                "prompt": prob["prompt"],
                "expected": prob["answer"],
                "response": tokenizer.decode(res.generated_ids),
                "pred": sc["pred"],
                "correct": bool(sc["correct"]),
                "reward": float(sc["reward"]),
                "tool_calls": [
                    {"code": code, "ok": bool(ok), "output": output} for code, ok, output in res.tool_calls
                ],
                "finished": bool(res.finished),
                "gen_tokens": len(res.generated_ids),
            }
        )
    return records


def run_greedy_eval(engine, problems, tokenizer, max_len, max_new_tokens, stop_ids, tool_ids, max_tool_calls, format_bonus, seed, stage, step):
    """Evaluate greedy decoding accuracy and tool rates on the fixed held-out problem set."""
    raw_prompts = [format_chat_prompt(tokenizer, prob["prompt"]) for prob in problems]
    prompts = fit_prompts(raw_prompts, max_len)
    results = engine.generate(
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        temperature=GREEDY_TEMPERATURE,
        top_k=GREEDY_TOP_K,
        stop_tokens=stop_ids,
        seed=seed,
        python_tool_tokens=tool_ids,
        max_tool_calls=max_tool_calls,
    )
    scores = [
        score_math_response(tokenizer.decode(res.generated_ids), prob["answer"], res.tool_calls, format_bonus=format_bonus)
        for prob, res in zip(problems, results)
    ]
    n = len(scores)
    eval_acc = sum(int(sc["correct"]) for sc in scores) / n
    eval_tool_rate = sum(int(sc["used_tool"]) for sc in scores) / n
    eval_tool_ok_rate = sum(int(sc["tool_ok"]) for sc in scores) / n
    samples = build_sample_records(problems, results, scores, tokenizer, stage, step, MAX_SAMPLES_PER_SNAPSHOT)
    return eval_acc, eval_tool_rate, eval_tool_ok_rate, samples


def format_log_row(values):
    """Format one CSV row using RL_LOG_FORMATS, writing BLANK for omitted columns."""
    return ",".join(
        BLANK if value is None else fmt.format(value) for fmt, value in zip(RL_LOG_FORMATS.values(), values)
    )


def validate_file_arg(raw, flag_name, required_for_task):
    """Validate an optional-sentinel file path CLI flag and return a Path or None."""
    if raw == NONE_SENTINEL:
        if required_for_task:
            fail(f"{flag_name} cannot be {NONE_SENTINEL!r} for this --task")
        return None
    path = Path(raw)
    if not path.is_file() or not path.stat().st_size:
        fail(f"{flag_name} file {path} is missing or empty")
    return path


def validate_inputs(args):
    """Validate all CLI flags, paths, tokenizer tokens, config settings, and datasets before work."""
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
        "max_tool_calls",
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
    if args.format_bonus > REWARD_CORRECT:
        fail(f"--format-bonus must not exceed {REWARD_CORRECT}")
    if args.warmup_steps + args.cooldown_steps > args.steps:
        fail("--warmup-steps plus --cooldown-steps must not exceed --steps")
    if args.task == TASK_MIXED and args.prompts_per_step % MIXED_TASK_DIVISOR:
        fail(f"--task {TASK_MIXED} requires an even --prompts-per-step")
    if args.task == TASK_ALL_MATH and args.prompts_per_step % ALL_MATH_DIVISOR:
        fail(f"--task {TASK_ALL_MATH} requires --prompts-per-step divisible by {ALL_MATH_DIVISOR}")

    total_rollouts = args.prompts_per_step * args.group_size
    if total_rollouts % args.train_batch_size:
        fail(f"prompts_per_step * group_size ({total_rollouts}) must be divisible by --train-batch-size ({args.train_batch_size})")

    valid_levels = HARD_VALID_LEVELS if args.task == TASK_HARD_MATH else VALID_LEVELS
    levels = parse_levels(args.levels, valid_levels)
    max_problem_seed = args.seed + args.steps * PROBLEM_SEED_STRIDE
    if args.task in (TASK_ARITHMETIC, TASK_MIXED, TASK_ALL_MATH) and args.seed <= PYMATH_EVAL_SEED <= max_problem_seed:
        fail(f"problem seed range [{args.seed}, {max_problem_seed}] overlaps held-out eval seed {PYMATH_EVAL_SEED}")
    if args.task in (TASK_HARD_MATH, TASK_ALL_MATH) and args.seed <= HARD_MATH_EVAL_SEED <= max_problem_seed:
        fail(f"problem seed range [{args.seed}, {max_problem_seed}] overlaps held-out eval seed {HARD_MATH_EVAL_SEED}")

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

    start_config_path = args.start / CONFIG_FILE
    start_weights_path = args.start / WEIGHTS_FILE
    for path in (args.tokenizer, start_config_path, start_weights_path):
        if not path.is_file() or not path.stat().st_size:
            fail(f"{path} is missing or empty")

    gsm8k_train_path = validate_file_arg(
        args.gsm8k_train, "--gsm8k-train", args.task in (TASK_GSM8K, TASK_MIXED, TASK_ALL_MATH)
    )
    gsm8k_test_path = validate_file_arg(args.gsm8k_test, "--gsm8k-test", args.task in (TASK_GSM8K, TASK_ALL_MATH))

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

    tool_ids = None
    if args.max_tool_calls > NO_TOOL_CALLS:
        try:
            tool_ids = python_tool_token_ids(tokenizer)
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

    gsm8k_pool = None
    if gsm8k_train_path is not None and args.task in (TASK_GSM8K, TASK_MIXED, TASK_ALL_MATH):
        try:
            gsm8k_train = load_gsm8k_problems(gsm8k_train_path)
        except LOAD_ERRORS as error:
            fail(f"{gsm8k_train_path} is not readable: {error}")
        if not gsm8k_train:
            fail(f"{gsm8k_train_path} contains no GSM8K problems")
        gsm8k_pool = ShuffledProblemPool(gsm8k_train, args.seed)

    if args.task in (TASK_GSM8K, TASK_ALL_MATH):
        try:
            eval_problems = load_gsm8k_problems(gsm8k_test_path, limit=args.eval_n)
        except LOAD_ERRORS as error:
            fail(f"{gsm8k_test_path} is not readable: {error}")
        if len(eval_problems) < args.eval_n:
            fail(f"{gsm8k_test_path} has only {len(eval_problems)} problems, need --eval-n {args.eval_n}")
    elif args.task == TASK_HARD_MATH:
        eval_problems = generate_hard_math_problems(args.eval_n, HARD_MATH_EVAL_SEED, HARD_VALID_LEVELS)
    else:
        eval_problems = generate_math_problems(args.eval_n, PYMATH_EVAL_SEED, VALID_LEVELS)

    return started_config, tokenizer, stop_ids, tool_ids, levels, gsm8k_pool, eval_problems


def parse_args():
    """Parse all required GRPO CLI arguments with no defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, required=True, help=f"starting model directory with {WEIGHTS_FILE} and {CONFIG_FILE}")
    parser.add_argument("--tokenizer", type=Path, required=True, help="path to tokenizer.json")
    parser.add_argument("--output", type=Path, required=True, help=f"output directory for {WEIGHTS_FILE}, {CONFIG_FILE}, {RL_LOG_FILE}, and {SAMPLES_FILE}")
    parser.add_argument("--gsm8k-train", type=str, required=True, help=f"GSM8K train parquet path or {NONE_SENTINEL!r} for arithmetic-only")
    parser.add_argument("--gsm8k-test", type=str, required=True, help=f"GSM8K test parquet path or {NONE_SENTINEL!r} for arithmetic/mixed")
    parser.add_argument("--task", choices=TASKS, required=True, help="RL problem distribution")
    parser.add_argument("--levels", type=str, required=True, help="comma-separated procedural math levels (1-4 for arithmetic/mixed, 5-7 for hard_math)")
    parser.add_argument("--max-len", type=int, required=True, help="maximum full sequence length for KV cache and policy updates")
    parser.add_argument("--max-new-tokens", type=int, required=True, help="maximum generated tokens per rollout")
    parser.add_argument("--prompts-per-step", type=int, required=True, help="unique problems sampled per RL step")
    parser.add_argument("--group-size", type=int, required=True, help="rollouts generated per prompt for group-relative advantages")
    parser.add_argument("--train-batch-size", type=int, required=True, help="microbatch rows per policy forward/backward pass")
    parser.add_argument("--ppo-epochs", type=int, required=True, help="policy optimization epochs per rollout batch")
    parser.add_argument("--steps", type=int, required=True, help="total RL rollout-and-update steps")
    parser.add_argument("--temperature", type=float, required=True, help="rollout sampling temperature")
    parser.add_argument("--top-k", type=int, required=True, help="rollout top-k sampling cutoff")
    parser.add_argument("--max-tool-calls", type=int, required=True, help="maximum Python tool calls per rollout (0 disables tool)")
    parser.add_argument("--format-bonus", type=float, required=True, help="reward for wrong answers with valid non-empty tool execution")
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
    parser.add_argument("--eval-n", type=int, required=True, help="held-out problems evaluated per check")
    parser.add_argument("--seed", type=int, required=True, help="base random seed for problem sampling and rollouts")
    return parser.parse_args()


def main():
    """Run GRPO post-training with batched KV-cached rollouts, periodic eval, and artifact saving."""
    args = parse_args()
    started_config, tokenizer, stop_ids, tool_ids, levels, gsm8k_pool, eval_problems = validate_inputs(args)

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
        f"{num_params} parameters, task={args.task}, rollouts/step={total_rollouts} "
        f"({args.prompts_per_step}x{args.group_size}), microbatches={num_micro}x{args.train_batch_size}, "
        f"steps={args.steps}, kl={args.kl_coef}",
        file=sys.stderr,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / CONFIG_FILE).write_text(json.dumps(config, indent=CONFIG_INDENT) + "\n")

    mid_step = args.steps // MIDPOINT_DIVISOR
    snapshots = []
    best_eval_acc = -ONE
    best_eval_step = INITIAL_STEP
    final_eval_acc = ZERO
    opt_step = INITIAL_STEP
    total_seconds = ZERO

    with open(args.output / RL_LOG_FILE, "w") as log:
        print(",".join(RL_LOG_FORMATS), file=log, flush=True)

        eval_started = time.perf_counter()
        eval_acc, eval_tool_rate, eval_tool_ok_rate, start_samples = run_greedy_eval(
            engine=engine,
            problems=eval_problems,
            tokenizer=tokenizer,
            max_len=args.max_len,
            max_new_tokens=args.max_new_tokens,
            stop_ids=stop_ids,
            tool_ids=tool_ids,
            max_tool_calls=args.max_tool_calls,
            format_bonus=args.format_bonus,
            seed=args.seed,
            stage=STAGE_START,
            step=INITIAL_STEP,
        )
        total_seconds += time.perf_counter() - eval_started
        best_eval_acc = eval_acc
        best_eval_step = INITIAL_STEP
        final_eval_acc = eval_acc
        snapshots.append({"stage": STAGE_START, "step": INITIAL_STEP, "eval_acc": eval_acc, "samples": start_samples})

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
            eval_acc,
            eval_tool_rate,
            eval_tool_ok_rate,
        )
        print(format_log_row(step0_row), file=log, flush=True)
        print(
            f"step 0 eval_acc={eval_acc:.4f} eval_tool_rate={eval_tool_rate:.4f} "
            f"eval_tool_ok={eval_tool_ok_rate:.4f} ({total_seconds:.1f}s)",
            file=sys.stderr,
        )

        mid_captured = False
        for step in range(FIRST_STEP, args.steps + 1):
            step_started = time.perf_counter()
            problems = draw_step_problems(step, args.task, args.prompts_per_step, args.seed, levels, gsm8k_pool)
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
                python_tool_tokens=tool_ids,
                max_tool_calls=args.max_tool_calls,
            )

            scores = [
                score_math_response(
                    tokenizer.decode(res.generated_ids),
                    prob["answer"],
                    res.tool_calls,
                    format_bonus=args.format_bonus,
                )
                for prob, res in zip(expanded_problems, results)
            ]
            rewards = [sc["reward"] for sc in scores]
            advantages, active_group_frac = compute_group_advantages(rewards, args.group_size)

            mean_reward = float(np.mean(rewards))
            train_acc = sum(int(sc["correct"]) for sc in scores) / total_rollouts
            tool_rate = sum(int(sc["used_tool"]) for sc in scores) / total_rollouts
            tool_ok_rate = sum(int(sc["tool_ok"]) for sc in scores) / total_rollouts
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
            eval_acc = None
            eval_tool_rate = None
            eval_tool_ok_rate = None
            if do_eval:
                eval_stage = STAGE_END if step == args.steps else STAGE_MID
                eval_acc, eval_tool_rate, eval_tool_ok_rate, eval_samples = run_greedy_eval(
                    engine=engine,
                    problems=eval_problems,
                    tokenizer=tokenizer,
                    max_len=args.max_len,
                    max_new_tokens=args.max_new_tokens,
                    stop_ids=stop_ids,
                    tool_ids=tool_ids,
                    max_tool_calls=args.max_tool_calls,
                    format_bonus=args.format_bonus,
                    seed=args.seed,
                    stage=eval_stage,
                    step=step,
                )
                if eval_acc > best_eval_acc:
                    best_eval_acc = eval_acc
                    best_eval_step = step
                if step == args.steps:
                    final_eval_acc = eval_acc
                    snapshots.append({"stage": STAGE_END, "step": step, "eval_acc": eval_acc, "samples": eval_samples})
                elif not mid_captured and step >= mid_step and mid_step > INITIAL_STEP:
                    mid_captured = True
                    snapshots.append({"stage": STAGE_MID, "step": step, "eval_acc": eval_acc, "samples": eval_samples})
            elif not mid_captured and step == mid_step and INITIAL_STEP < mid_step < args.steps:
                mid_captured = True
                mid_samples = build_sample_records(
                    expanded_problems, results, scores, tokenizer, STAGE_MID, step, MAX_SAMPLES_PER_SNAPSHOT
                )
                snapshots.append({"stage": STAGE_MID, "step": step, "eval_acc": None, "samples": mid_samples})

            total_seconds += time.perf_counter() - step_started
            row = (
                step,
                total_seconds,
                mean_reward,
                train_acc,
                tool_rate,
                tool_ok_rate,
                active_group_frac,
                mean_gen_len,
                pg_loss_val,
                kl_val,
                grad_norm_val,
                clip_frac_val,
                scale,
                eval_acc,
                eval_tool_rate,
                eval_tool_ok_rate,
            )
            print(format_log_row(row), file=log, flush=True)
            status = " [skip zero-var]" if skip_update else ""
            eval_msg = (
                f" | eval_acc={eval_acc:.4f} eval_tool={eval_tool_rate:.4f}"
                if eval_acc is not None
                else ""
            )
            print(
                f"step {step}/{args.steps} r={mean_reward:.4f} acc={train_acc:.4f} tool={tool_rate:.4f} "
                f"active={active_group_frac:.2f} len={mean_gen_len:.1f} pg={pg_loss_val:.4f} "
                f"kl={kl_val:.4f} gn={grad_norm_val:.4f}{status}{eval_msg} ({total_seconds:.1f}s)",
                file=sys.stderr,
            )

    save(args.output / WEIGHTS_FILE, unflatten(weights))
    samples_payload = {
        "task": args.task,
        "best_eval_acc": best_eval_acc,
        "best_eval_step": best_eval_step,
        "final_eval_acc": final_eval_acc,
        "snapshots": snapshots,
    }
    (args.output / SAMPLES_FILE).write_text(json.dumps(samples_payload, indent=CONFIG_INDENT, ensure_ascii=False) + "\n")
    print(
        f"done: best_eval_acc={best_eval_acc:.4f} (step {best_eval_step}), "
        f"final_eval_acc={final_eval_acc:.4f}, saved to {args.output}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
