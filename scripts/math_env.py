"""Shared chat prompt formatting, procedural math problem generation, GSM8K loading, and answer scoring."""

import math
from pathlib import Path
import random
import re

import pyarrow.parquet as pq

# Special token names matching tokenizer.json, infer.py, and prepare_sft.py.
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
CHAT_REQUIRED_TOKENS = (BOS_TOKEN, USER_START_TOKEN, USER_END_TOKEN, ASSISTANT_START_TOKEN)
SYSTEM_REQUIRED_TOKENS = (SYSTEM_START_TOKEN, SYSTEM_END_TOKEN)
CHAT_STOP_TOKEN_NAMES = (ASSISTANT_END_TOKEN, BOS_TOKEN)

# Problem difficulty levels, limits, and prompt templates.
VALID_LEVELS = (1, 2, 3, 4)
DEFAULT_LEVELS = (1, 2, 3, 4)
GSM8K_LEVEL = 0
MAX_ANSWER_ABS = 1e7
MAX_ATTEMPTS_MULTIPLIER = 30
ADD_SUB_OPS = ("+", "-")
ANSWER_FORMAT_INSTRUCTION = "End your response with #### followed by the numerical answer."
EXPR_PROMPT_TEMPLATE = f"Compute: {{expr}}\n{ANSWER_FORMAT_INSTRUCTION}"
WORD_PROMPT_TEMPLATE = f"{{text}}\n{ANSWER_FORMAT_INSTRUCTION}"
GSM8K_PROMPT_TEMPLATE = "{question}\nEnd your response with #### followed by the final number."

# Level 1 integer arithmetic generator bounds.
L1_NUM_PATTERNS = 5
L1_BIG_MIN = 12
L1_BIG_MAX = 999
L1_SMALL_MIN = 3
L1_SMALL_MAX = 99

# Level 2 float, division, and sqrt generator bounds.
L2_NUM_PATTERNS = 5
L2_INT_MIN = 10
L2_INT_MAX = 999
L2_DIV_MIN = 2
L2_DIV_MAX = 89
L2_TERM_MIN = 1
L2_TERM_MAX = 60
L2_SQRT_MIN = 2
L2_SQRT_MAX = 180
L2_FLOAT_MIN = 1.5
L2_FLOAT_MAX = 250.0
L2_FLOAT_DIGITS = 2

# Level 3 nested transcendental and power generator bounds.
L3_NUM_PATTERNS = 6
L3_COEFF_MIN = 2
L3_COEFF_MAX = 250
L3_DIV_MIN = 2
L3_DIV_MAX = 60
L3_PI_DIV_MIN = 2
L3_PI_DIV_MAX = 12
L3_LOG_MIN = 2
L3_LOG_MAX = 500
L3_SQRT_MIN = 2
L3_SQRT_MAX = 200
L3_SHIFT_MIN = 1
L3_SHIFT_MAX = 15
L3_COS_SHIFT_MIN = 2
L3_COS_SHIFT_MAX = 8
L3_RAD_MIN = 1
L3_RAD_MAX = 40
L3_BASE_MIN = 2
L3_BASE_MAX = 12
L3_EXP_MIN = 0.2
L3_EXP_MAX = 5.0
L3_EXP_DIGITS = 2
L3_ANGLE_MIN = 0.1
L3_ANGLE_MAX = 6.0
L3_ANGLE_DIGITS = 2

# Level 4 word-wrapped multi-step calculation bounds and constants.
L4_NUM_PATTERNS = 5
L4_PRINCIPAL_MIN = 200
L4_PRINCIPAL_MAX = 9500
L4_PRINCIPAL_STEP = 50
L4_RATE_MIN = 1.5
L4_RATE_MAX = 12.5
L4_RATE_DIGITS = 1
L4_YEARS_MIN = 2
L4_YEARS_MAX = 15
L4_FACTOR_DIGITS = 4
L4_PERCENT_BASE = 100.0
L4_PERCENT_INT_BASE = 100
L4_RADIUS_MIN = 2.0
L4_RADIUS_MAX = 45.0
L4_HEIGHT_MIN = 3.0
L4_HEIGHT_MAX = 40.0
L4_GEOM_DIGITS = 1
L4_LEG_MIN = 5
L4_LEG_MAX = 80
L4_FAHR_MIN = 40.0
L4_FAHR_MAX = 210.0
L4_FAHR_OFFSET = 32
L4_FAHR_NUM = 5
L4_FAHR_DEN = 9
L4_MILES_MIN = 5.0
L4_MILES_MAX = 350.0
L4_HOURS_MIN = 0.5
L4_HOURS_MAX = 12.0
L4_KM_PER_MILE = 1.60934
L4_CONV_DIGITS = 1
L4_SCORE_MIN = 50
L4_SCORE_MAX = 100
L4_WEIGHT_MIN = 1
L4_WEIGHT_MAX = 9
L4_PRICE_MIN = 25.0
L4_PRICE_MAX = 850.0
L4_PRICE_DIGITS = 2
L4_DISC_MIN = 5
L4_DISC_MAX = 45
L4_TAX_MIN = 4.0
L4_TAX_MAX = 11.5
L4_TAX_DIGITS = 1
L4_SUB_CHOICES = 2

# Safe Python math namespace used to compute exact procedural answers.
MATH_EVAL_GLOBALS = {"__builtins__": {}}
MATH_EVAL_LOCALS = {
    "math": math,
    "sqrt": math.sqrt,
    "log": math.log,
    "sin": math.sin,
    "cos": math.cos,
    "exp": math.exp,
    "pi": math.pi,
    "e": math.e,
}

# GSM8K parquet column names and answer delimiter.
COL_QUESTION = "question"
COL_ANSWER = "answer"
GSM8K_ANSWER_SEP = "####"

# Number extraction patterns, numeric tolerance bounds, and reward values.
DEFAULT_REL_TOL = 1e-3
DEFAULT_ABS_TOL = 1e-3
ROUND_ACCEPT_DIGITS = (2, 3, 4)
ROUND_ACCEPT_TOL = 5e-5
DEFAULT_FORMAT_BONUS = 0.0
REWARD_CORRECT = 1.0
REWARD_WRONG = 0.0
THINK_CLOSED_RE = re.compile(re.escape(THINK_START_TOKEN) + r".*?" + re.escape(THINK_END_TOKEN), re.DOTALL)
THINK_OPEN_RE = re.compile(re.escape(THINK_START_TOKEN) + r".*$", re.DOTALL)
PYTHON_CLOSED_RE = re.compile(re.escape(PYTHON_START_TOKEN) + r".*?" + re.escape(PYTHON_END_TOKEN), re.DOTALL)
PYTHON_OPEN_RE = re.compile(re.escape(PYTHON_START_TOKEN) + r".*$", re.DOTALL)
UNSIGNED_NUM_PATTERN = r"(?:\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
NUMBER_PATTERN = rf"(?:[-+]?\$?|\$[-+]?){UNSIGNED_NUM_PATTERN}"
NUMBER_RE = re.compile(NUMBER_PATTERN)
HASH_ANSWER_RE = re.compile(rf"####\s*\**({NUMBER_PATTERN})")
ANSWER_PHRASE_RE = re.compile(rf"(?:answer|result)\s*(?:is(?:\s*:)?|=|:)\s*\**({NUMBER_PATTERN})", re.IGNORECASE)
BOXED_PREFIX = "\\boxed{"
OPEN_BRACE = "{"
CLOSE_BRACE = "}"
NUM_STRIP_CHARS = "$, \t\r\n"


def chat_stop_token_ids(tokenizer):
    """Return stop token ids for chat generation (<|assistant_end|> and <|bos|>)."""
    missing = [name for name in CHAT_STOP_TOKEN_NAMES if name not in tokenizer.special_tokens]
    if missing:
        raise ValueError(f"tokenizer is missing stop tokens: {', '.join(missing)}")
    return tuple(tokenizer.special_tokens[name] for name in CHAT_STOP_TOKEN_NAMES)


def format_chat_prompt(tokenizer, user_text, system_text=None) -> list[int]:
    """Encode an optional system message and user prompt into chat token ids ending at <|assistant_start|>."""
    if not isinstance(user_text, str):
        raise TypeError(f"user_text must be a str, got {type(user_text).__name__}")
    if system_text is not None and not isinstance(system_text, str):
        raise TypeError(f"system_text must be a str or None, got {type(system_text).__name__}")

    required = list(CHAT_REQUIRED_TOKENS)
    if system_text:
        required.extend(SYSTEM_REQUIRED_TOKENS)
    missing = [name for name in required if name not in tokenizer.special_tokens]
    if missing:
        raise ValueError(f"tokenizer is missing required chat tokens: {', '.join(missing)}")

    sp = tokenizer.special_tokens
    ids = [sp[BOS_TOKEN]]
    if system_text:
        ids.append(sp[SYSTEM_START_TOKEN])
        ids.extend(tokenizer.encode(system_text))
        ids.append(sp[SYSTEM_END_TOKEN])
    ids.append(sp[USER_START_TOKEN])
    ids.extend(tokenizer.encode(user_text))
    ids.append(sp[USER_END_TOKEN])
    ids.append(sp[ASSISTANT_START_TOKEN])
    return ids


def _format_decimal(value, digits):
    """Format a rounded float without trailing zeros or trailing decimal point."""
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def _make_level1(rng):
    """Generate a level-1 2-to-3-op integer arithmetic expression and prompt."""
    pattern = rng.randrange(L1_NUM_PATTERNS)
    a = rng.randint(L1_BIG_MIN, L1_BIG_MAX)
    b = rng.randint(L1_SMALL_MIN, L1_SMALL_MAX)
    c = rng.randint(L1_BIG_MIN, L1_BIG_MAX)
    d = rng.randint(L1_SMALL_MIN, L1_SMALL_MAX)
    op1 = rng.choice(ADD_SUB_OPS)
    op2 = rng.choice(ADD_SUB_OPS)
    if pattern == 0:
        expr = f"{a} * {b} {op1} {c}"
    elif pattern == 1:
        expr = f"({a} {op1} {c}) * {b}"
    elif pattern == 2:
        expr = f"{a} * {b} {op1} {c} * {d}"
    elif pattern == 3:
        expr = f"({a} {op1} {c}) * {b} {op2} {d}"
    else:
        expr = f"{a} {op1} {b} * ({c} {op2} {d})"
    return expr, EXPR_PROMPT_TEMPLATE.format(expr=expr)


def _make_level2(rng):
    """Generate a level-2 multi-op float, division, and sqrt expression and prompt."""
    pattern = rng.randrange(L2_NUM_PATTERNS)
    a = rng.randint(L2_INT_MIN, L2_INT_MAX)
    b = rng.randint(L2_DIV_MIN, L2_DIV_MAX)
    c = rng.randint(L2_TERM_MIN, L2_TERM_MAX)
    d = rng.randint(L2_TERM_MIN, L2_TERM_MAX)
    e = rng.randint(L2_TERM_MIN, L2_TERM_MAX)
    s = rng.randint(L2_SQRT_MIN, L2_SQRT_MAX)
    f1 = round(rng.uniform(L2_FLOAT_MIN, L2_FLOAT_MAX), L2_FLOAT_DIGITS)
    f2 = round(rng.uniform(L2_FLOAT_MIN, L2_FLOAT_MAX), L2_FLOAT_DIGITS)
    op1 = rng.choice(ADD_SUB_OPS)
    op2 = rng.choice(ADD_SUB_OPS)
    if pattern == 0:
        expr = f"{a} / {b} {op1} {c} {op2} {d} / sqrt({s})"
    elif pattern == 1:
        expr = f"({a} * {b} {op1} {c}) / sqrt({s}) {op2} {e}"
    elif pattern == 2:
        expr = f"{f1} / {b} {op1} {f2} * sqrt({s}) {op2} {d}"
    elif pattern == 3:
        expr = f"({a} {op1} {f1}) / ({b} + sqrt({s})) {op2} {c}"
    else:
        s2 = rng.randint(L2_SQRT_MIN, L2_SQRT_MAX)
        expr = f"{a} / sqrt({s}) {op1} {c} / {b} {op2} {f1} / sqrt({s2})"
    return expr, EXPR_PROMPT_TEMPLATE.format(expr=expr)


def _make_level3(rng):
    """Generate a level-3 nested well-defined transcendental and power expression and prompt."""
    pattern = rng.randrange(L3_NUM_PATTERNS)
    a = rng.randint(L3_COEFF_MIN, L3_COEFF_MAX)
    b = rng.randint(L3_DIV_MIN, L3_DIV_MAX)
    d = rng.randint(L3_COEFF_MIN, L3_COEFF_MAX)
    k = rng.randint(L3_PI_DIV_MIN, L3_PI_DIV_MAX)
    lg = rng.randint(L3_LOG_MIN, L3_LOG_MAX)
    s = rng.randint(L3_SQRT_MIN, L3_SQRT_MAX)
    m = rng.randint(L3_SHIFT_MIN, L3_SHIFT_MAX)
    cs = rng.randint(L3_COS_SHIFT_MIN, L3_COS_SHIFT_MAX)
    c = rng.randint(L3_RAD_MIN, L3_RAD_MAX)
    sq = rng.randint(L3_BASE_MIN, L3_BASE_MAX)
    ex = round(rng.uniform(L3_EXP_MIN, L3_EXP_MAX), L3_EXP_DIGITS)
    ang = round(rng.uniform(L3_ANGLE_MIN, L3_ANGLE_MAX), L3_ANGLE_DIGITS)
    op1 = rng.choice(ADD_SUB_OPS)
    if pattern == 0:
        expr = f"({a} * sin(pi / {k}) {op1} log({lg})) / (sqrt({s}) + {m})"
    elif pattern == 1:
        expr = f"(exp({ex}) + sqrt({c} + {sq}**2)) / (cos({ang}) + {cs})"
    elif pattern == 2:
        expr = f"({a} * pi / {b} {op1} {sq}**3) / (log({lg}) + e)"
    elif pattern == 3:
        expr = f"sqrt({c} + ({d} / {b})**2) * ({m} {op1} cos({ang})) + log({lg} * e)"
    elif pattern == 4:
        expr = f"((exp({ex}) {op1} {a} / {b}) * sin({ang}) + {sq}**2) / (1 + sqrt({s}))"
    else:
        expr = f"(({a} + {sq}**2) * log({lg}) {op1} {d} * e) / (sqrt({s}) + pi)"
    return expr, EXPR_PROMPT_TEMPLATE.format(expr=expr)


def _make_level4(rng):
    """Generate a level-4 short word-wrapped multi-step calculation expression and prompt."""
    pattern = rng.randrange(L4_NUM_PATTERNS)
    if pattern == 0:
        principal = rng.randrange(L4_PRINCIPAL_MIN, L4_PRINCIPAL_MAX + 1, L4_PRINCIPAL_STEP)
        rate_pct = round(rng.uniform(L4_RATE_MIN, L4_RATE_MAX), L4_RATE_DIGITS)
        years = rng.randint(L4_YEARS_MIN, L4_YEARS_MAX)
        factor_str = _format_decimal(1.0 + rate_pct / L4_PERCENT_BASE, L4_FACTOR_DIGITS)
        expr = f"{principal} * ({factor_str} ** {years})"
        text = f"An investment of ${principal:,} grows at {rate_pct:g}% annually for {years} years: compute {expr}."
    elif pattern == 1:
        if rng.randrange(L4_SUB_CHOICES) == 0:
            radius = round(rng.uniform(L4_RADIUS_MIN, L4_RADIUS_MAX), L4_GEOM_DIGITS)
            height = round(rng.uniform(L4_HEIGHT_MIN, L4_HEIGHT_MAX), L4_GEOM_DIGITS)
            expr = f"pi * ({radius} ** 2) * {height}"
            text = f"A cylinder has radius {radius} cm and height {height} cm. Compute its volume: {expr}."
        else:
            leg1 = rng.randint(L4_LEG_MIN, L4_LEG_MAX)
            leg2 = rng.randint(L4_LEG_MIN, L4_LEG_MAX)
            expr = f"{leg1} + {leg2} + sqrt({leg1}**2 + {leg2}**2)"
            text = f"A right triangle has legs {leg1} m and {leg2} m. Compute its perimeter: {expr}."
    elif pattern == 2:
        if rng.randrange(L4_SUB_CHOICES) == 0:
            temp_f = round(rng.uniform(L4_FAHR_MIN, L4_FAHR_MAX), L4_CONV_DIGITS)
            expr = f"({temp_f} - {L4_FAHR_OFFSET}) * {L4_FAHR_NUM} / {L4_FAHR_DEN}"
            text = f"Convert {temp_f} degrees Fahrenheit to Celsius: compute {expr}."
        else:
            miles = round(rng.uniform(L4_MILES_MIN, L4_MILES_MAX), L4_CONV_DIGITS)
            hours = round(rng.uniform(L4_HOURS_MIN, L4_HOURS_MAX), L4_CONV_DIGITS)
            expr = f"({miles} * {L4_KM_PER_MILE}) / {hours}"
            text = f"A car travels {miles} miles in {hours} hours (1 mile = {L4_KM_PER_MILE} km). Compute its average speed in km/h: {expr}."
    elif pattern == 3:
        v1 = rng.randint(L4_SCORE_MIN, L4_SCORE_MAX)
        v2 = rng.randint(L4_SCORE_MIN, L4_SCORE_MAX)
        v3 = rng.randint(L4_SCORE_MIN, L4_SCORE_MAX)
        w1 = rng.randint(L4_WEIGHT_MIN, L4_WEIGHT_MAX)
        w2 = rng.randint(L4_WEIGHT_MIN, L4_WEIGHT_MAX)
        w3 = rng.randint(L4_WEIGHT_MIN, L4_WEIGHT_MAX)
        expr = f"({v1} * {w1} + {v2} * {w2} + {v3} * {w3}) / ({w1} + {w2} + {w3})"
        text = f"Find the weighted average of {v1} (weight {w1}), {v2} (weight {w2}), and {v3} (weight {w3}): compute {expr}."
    else:
        price = round(rng.uniform(L4_PRICE_MIN, L4_PRICE_MAX), L4_PRICE_DIGITS)
        disc = rng.randint(L4_DISC_MIN, L4_DISC_MAX)
        tax = round(rng.uniform(L4_TAX_MIN, L4_TAX_MAX), L4_TAX_DIGITS)
        disc_str = _format_decimal((L4_PERCENT_INT_BASE - disc) / L4_PERCENT_BASE, L4_PRICE_DIGITS)
        tax_str = _format_decimal(1.0 + tax / L4_PERCENT_BASE, L4_FACTOR_DIGITS)
        expr = f"{price:.{L4_PRICE_DIGITS}f} * {disc_str} * {tax_str}"
        text = f"An item priced at ${price:.{L4_PRICE_DIGITS}f} has a {disc}% discount followed by {tax:g}% sales tax. Compute the final price: {expr}."
    return expr, WORD_PROMPT_TEMPLATE.format(text=text)


LEVEL_GENERATORS = {1: _make_level1, 2: _make_level2, 3: _make_level3, 4: _make_level4}


def generate_math_problems(count, seed, levels=DEFAULT_LEVELS) -> list[dict]:
    """Generate deterministic unique procedural math problems across the requested levels."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"count must be a non-negative int, got {count!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    level_tuple = tuple(levels)
    if not level_tuple:
        raise ValueError("levels must be non-empty")
    for lvl in level_tuple:
        if isinstance(lvl, bool) or not isinstance(lvl, int) or lvl not in VALID_LEVELS:
            raise ValueError(f"level must be in {VALID_LEVELS}, got {lvl!r}")
    if count == 0:
        return []

    rng = random.Random(seed)
    seen = set()
    problems = []
    max_attempts = count * MAX_ATTEMPTS_MULTIPLIER
    attempts = 0

    while len(problems) < count and attempts < max_attempts:
        attempts += 1
        level = level_tuple[len(problems) % len(level_tuple)]
        expr, prompt = LEVEL_GENERATORS[level](rng)
        if expr in seen:
            continue
        try:
            raw_val = eval(expr, MATH_EVAL_GLOBALS, MATH_EVAL_LOCALS)
        except (ArithmeticError, ValueError):
            continue
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            continue
        ans = float(raw_val)
        if not math.isfinite(ans) or abs(ans) > MAX_ANSWER_ABS:
            continue
        seen.add(expr)
        idx = len(problems)
        problems.append(
            {
                "id": f"pymath_s{seed}_l{level}_{idx:05d}",
                "level": level,
                "expr": expr,
                "prompt": prompt,
                "answer": ans,
            }
        )

    if len(problems) < count:
        raise RuntimeError(f"generated only {len(problems)} unique problems out of {count}")
    return problems


def load_gsm8k_problems(parquet_path, limit=0) -> list[dict]:
    """Load GSM8K questions and ground-truth float answers from a parquet file."""
    path = Path(parquet_path)
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"GSM8K parquet file is missing or empty: {path}")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"limit must be a non-negative int, got {limit!r}")

    table = pq.read_table(path, columns=[COL_QUESTION, COL_ANSWER])
    questions = table.column(COL_QUESTION).to_pylist()
    answers = table.column(COL_ANSWER).to_pylist()
    if limit > 0:
        questions = questions[:limit]
        answers = answers[:limit]

    problems = []
    for idx, (question, answer_text) in enumerate(zip(questions, answers)):
        if not isinstance(question, str) or not isinstance(answer_text, str):
            raise ValueError(f"GSM8K row {idx} in {path} has non-string question or answer")
        if GSM8K_ANSWER_SEP not in answer_text:
            raise ValueError(f"GSM8K row {idx} in {path} lacks {GSM8K_ANSWER_SEP!r} delimiter")
        raw_num = answer_text.rsplit(GSM8K_ANSWER_SEP, 1)[1].strip()
        ans = _parse_number(raw_num)
        if ans is None:
            raise ValueError(f"GSM8K row {idx} in {path} has unparseable answer {raw_num!r}")
        problems.append(
            {
                "id": f"gsm8k_{idx:05d}",
                "level": GSM8K_LEVEL,
                "expr": "",
                "prompt": GSM8K_PROMPT_TEMPLATE.format(question=question.strip()),
                "answer": ans,
            }
        )
    return problems


def _parse_number(raw):
    """Parse a matched numeric string with optional $, commas, and sign into a finite float."""
    cleaned = raw.translate(str.maketrans("", "", NUM_STRIP_CHARS))
    if not cleaned:
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _last_number(text):
    """Return the last finite float found in text, or None if no number matches."""
    matches = NUMBER_RE.findall(text)
    for raw in reversed(matches):
        val = _parse_number(raw)
        if val is not None:
            return val
    return None


def _extract_boxed_contents(text):
    """Extract all brace-balanced payloads inside LaTeX \\boxed{...} expressions."""
    contents = []
    pos = 0
    prefix_len = len(BOXED_PREFIX)
    while True:
        start = text.find(BOXED_PREFIX, pos)
        if start < 0:
            break
        cursor = start + prefix_len
        depth = 1
        while cursor < len(text) and depth > 0:
            ch = text[cursor]
            if ch == OPEN_BRACE:
                depth += 1
            elif ch == CLOSE_BRACE:
                depth -= 1
            cursor += 1
        if depth == 0:
            contents.append(text[start + prefix_len : cursor - 1])
            pos = cursor
        else:
            pos = start + prefix_len
    return contents


def extract_number(text) -> float | None:
    """Extract the final numerical answer from a model response, ignoring think and python code blocks."""
    if not isinstance(text, str) or not text.strip():
        return None

    cleaned = THINK_CLOSED_RE.sub(" ", text)
    cleaned = THINK_OPEN_RE.sub(" ", cleaned)
    cleaned = PYTHON_CLOSED_RE.sub(" ", cleaned)
    cleaned = PYTHON_OPEN_RE.sub(" ", cleaned)

    hash_matches = HASH_ANSWER_RE.findall(cleaned)
    for raw in reversed(hash_matches):
        val = _parse_number(raw)
        if val is not None:
            return val

    for payload in reversed(_extract_boxed_contents(cleaned)):
        val = _last_number(payload)
        if val is not None:
            return val

    phrase_matches = ANSWER_PHRASE_RE.findall(cleaned)
    for raw in reversed(phrase_matches):
        val = _parse_number(raw)
        if val is not None:
            return val

    search_region = cleaned.rsplit(OUTPUT_END_TOKEN, 1)[1] if OUTPUT_END_TOKEN in cleaned else cleaned
    return _last_number(search_region)


def is_correct_number(pred, expected, rel_tol=DEFAULT_REL_TOL, abs_tol=DEFAULT_ABS_TOL) -> bool:
    """Return True if pred matches expected within tolerance or rounded to 2, 3, or 4 decimal places."""
    if pred is None or isinstance(pred, bool) or not isinstance(pred, (int, float)):
        return False
    if isinstance(expected, bool) or not isinstance(expected, (int, float)):
        return False
    if not math.isfinite(pred) or not math.isfinite(expected):
        return False
    if abs(pred - expected) <= max(abs_tol, rel_tol * abs(expected)):
        return True
    for digits in ROUND_ACCEPT_DIGITS:
        if abs(pred - round(expected, digits)) <= ROUND_ACCEPT_TOL:
            return True
    return False


def score_math_response(text, expected, tool_calls, format_bonus=DEFAULT_FORMAT_BONUS) -> dict:
    """Score a generated math response and return correctness, parsed value, reward, and tool flags."""
    pred = extract_number(text)
    correct = is_correct_number(pred, expected)
    calls = list(tool_calls) if tool_calls else []
    used_tool = bool(calls)
    tool_ok = used_tool and all(bool(str(code).strip()) and bool(ok) for code, ok, _ in calls)
    if correct:
        reward = REWARD_CORRECT
    elif used_tool and tool_ok:
        reward = float(format_bonus)
    else:
        reward = REWARD_WRONG
    return {
        "correct": correct,
        "pred": pred,
        "reward": reward,
        "used_tool": used_tool,
        "tool_ok": tool_ok,
    }
