"""Procedural generator of Level 5-7 multi-step programmatic Python math problems."""

import math
import random

# Difficulty levels, uniqueness limits, answer bounds, and prompt formatting.
VALID_LEVELS = (5, 6, 7)
DEFAULT_LEVELS = (5, 6, 7)
MAX_ANSWER_ABS = 1e7
MAX_FLOAT_ANSWER_ABS = 1e5
MAX_ATTEMPTS_MULTIPLIER = 30
ID_TEMPLATE = "hardmath_s{seed}_l{level}_{idx:05d}"
ANSWER_INSTRUCTION = "Use Python if helpful, and end your response with #### followed by the numerical answer."
PROMPT_TEMPLATE = f"{{text}}\n{ANSWER_INSTRUCTION}"
SIGN_CHOICES = (-1, 1)
BINARY_CHOICES = 2
ZERO = 0
ONE = 1

# Category names emitted in problem dicts.
CAT_QUADRATIC_ROOT = "quadratic_root"
CAT_LINEAR_SYSTEM = "linear_system_2x2"
CAT_GEOMETRIC_SERIES = "geometric_series"
CAT_ARITHMETIC_SERIES = "arithmetic_series"
CAT_PRIME_SUM = "prime_sum"
CAT_POWER_DIGIT_SUM = "power_digit_sum"
CAT_MOD_POW = "mod_pow"
CAT_DIVISOR_COUNT = "divisor_count"
CAT_DIVISOR_SUM = "divisor_sum"
CAT_FIBONACCI_MOD = "fibonacci_mod"
CAT_BINOMIAL_PROB = "binomial_prob"
CAT_POPULATION_VAR = "population_variance"
CAT_POPULATION_STD = "population_std"
CAT_COMPOUND_SAVINGS = "compound_savings"
CAT_COMMITTEE_COMB = "committee_comb"

# Level 5 algebra and series generator bounds.
L5_QUAD_A_MIN = 1
L5_QUAD_A_MAX = 12
L5_QUAD_B_ABS_MIN = 2
L5_QUAD_B_ABS_MAX = 40
L5_QUAD_C_MIN = -60
L5_QUAD_C_MAX = 60
L5_QUAD_DISC_FACTOR = 4
L5_QUAD_DENOM_FACTOR = 2
L5_SYS_COEFF_ABS_MIN = 1
L5_SYS_COEFF_ABS_MAX = 12
L5_SYS_RHS_MIN = -40
L5_SYS_RHS_MAX = 40
L5_GEO_FLOAT_A_MIN = 2
L5_GEO_FLOAT_A_MAX = 50
L5_GEO_FLOAT_N_MIN = 6
L5_GEO_FLOAT_N_MAX = 16
L5_GEO_FLOAT_RATIOS = (0.5, 0.6, 0.75, 0.8, 0.85, 0.9, 1.1, 1.15, 1.2, 1.25, 1.5, -0.5, -0.75, -0.8)
L5_GEO_RATIO_DIGITS = 2
L5_GEO_INT_A_MIN = 1
L5_GEO_INT_A_MAX = 20
L5_GEO_INT_N_MIN = 6
L5_GEO_INT_N_MAX = 12
L5_GEO_INT_RATIOS = (2, 3, -2, -3)
L5_ARITH_A_MIN = -50
L5_ARITH_A_MAX = 100
L5_ARITH_D_ABS_MIN = 1
L5_ARITH_D_ABS_MAX = 25
L5_ARITH_N_MIN = 15
L5_ARITH_N_MAX = 250

# Level 6 number theory and algorithmic loop generator bounds.
L6_PRIME_MIN = 2
L6_PRIME_A_MAX = 420
L6_PRIME_MIN_SPAN = 30
L6_PRIME_MAX = 500
L6_DIGIT_BASE_MIN = 2
L6_DIGIT_BASE_MAX = 19
L6_DIGIT_BASE_SKIP = 10
L6_DIGIT_EXP_MIN = 5
L6_DIGIT_EXP_MAX = 30
L6_MOD_BASE_MIN = 3
L6_MOD_BASE_MAX = 99
L6_MOD_EXP_MIN = 10
L6_MOD_EXP_MAX = 500
L6_MOD_M_MIN = 17
L6_MOD_M_MAX = 997
L6_DIV_N_MIN = 100
L6_DIV_N_MAX = 5000
L6_FIB_K_MIN = 20
L6_FIB_K_MAX = 80
L6_FIB_M_MIN = 100
L6_FIB_M_MAX = 9999

# Level 7 combinatorics, probability, statistics, and compound savings bounds.
L7_BINOM_N_MIN = 8
L7_BINOM_N_MAX = 20
L7_BINOM_K_MARGIN = 2
L7_BINOM_PROBS = (0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7)
L7_BINOM_MIN_PROB = 5e-3
L7_BINOM_PROB_DIGITS = 2
L7_STAT_LEN_MIN = 6
L7_STAT_LEN_MAX = 10
L7_STAT_VAL_MIN = 1
L7_STAT_VAL_MAX = 100
L7_STAT_MIN_UNIQUE = 2
L7_SAV_PRINCIPAL_MIN = 500
L7_SAV_PRINCIPAL_MAX = 10000
L7_SAV_PRINCIPAL_STEP = 100
L7_SAV_ANNUAL_RATES_PCT = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 10.0)
L7_SAV_MONTHLY_ANNUAL_RATES_PCT = (3.0, 3.6, 4.8, 6.0, 7.2, 8.4, 9.0, 9.6, 12.0)
L7_SAV_ANNUAL_DEP_MIN = 100
L7_SAV_ANNUAL_DEP_MAX = 2000
L7_SAV_ANNUAL_DEP_STEP = 50
L7_SAV_MONTHLY_DEP_MIN = 50
L7_SAV_MONTHLY_DEP_MAX = 500
L7_SAV_MONTHLY_DEP_STEP = 25
L7_SAV_YEARS_MIN = 3
L7_SAV_YEARS_MAX = 15
L7_SAV_MONTHS_MIN = 6
L7_SAV_MONTHS_MAX = 36
L7_SAV_RATE_DIGITS = 4
L7_SAV_PCT_DIGITS = 1
L7_PERCENT_BASE = 100.0
L7_MONTHS_PER_YEAR = 12
L7_COMB_N_MIN = 5
L7_COMB_N_MAX = 15
L7_COMB_K_MIN = 2
L7_COMB_K_MAX = 5
L7_COMB_GROUP_PAIRS = (
    ("engineers", "designers"),
    ("scientists", "analysts"),
    ("doctors", "nurses"),
    ("teachers", "students"),
    ("seniors", "juniors"),
    ("chemists", "physicists"),
)


def _format_decimal(value, digits):
    """Format a rounded float without trailing zeros or trailing decimal point."""
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def _signed_nonzero(rng, abs_min, abs_max):
    """Sample a non-zero integer with random sign and magnitude in [abs_min, abs_max]."""
    return rng.choice(SIGN_CHOICES) * rng.randint(abs_min, abs_max)


def _format_quadratic(a, b, c):
    """Format a*x^2 + b*x + c = 0 cleanly without redundant signs or unit leading coefficient."""
    a_part = "x^2" if a == ONE else f"{a}x^2"
    b_sign = "+" if b > ZERO else "-"
    b_mag = "" if abs(b) == ONE else str(abs(b))
    c_sign = "+" if c > ZERO else "-"
    return f"{a_part} {b_sign} {b_mag}x {c_sign} {abs(c)} = 0"


def _format_linear_eq(cx, cy, rhs):
    """Format cx*x + cy*y = rhs cleanly for non-zero integer coefficients."""
    if cx == ONE:
        x_part = "x"
    elif cx == -ONE:
        x_part = "-x"
    else:
        x_part = f"{cx}x"
    y_sign = "+" if cy > ZERO else "-"
    y_mag = "" if abs(cy) == ONE else str(abs(cy))
    return f"{x_part} {y_sign} {y_mag}y = {rhs}"


def _make_quadratic(rng):
    """Generate a quadratic equation with guaranteed positive discriminant asking for its larger real root."""
    a = rng.randint(L5_QUAD_A_MIN, L5_QUAD_A_MAX)
    b = _signed_nonzero(rng, L5_QUAD_B_ABS_MIN, L5_QUAD_B_ABS_MAX)
    c_upper = min(L5_QUAD_C_MAX, (b * b - ONE) // (L5_QUAD_DISC_FACTOR * a))
    if c_upper >= ONE and rng.randrange(BINARY_CHOICES) == ZERO:
        c = rng.randint(ONE, c_upper)
    else:
        c = rng.randint(L5_QUAD_C_MIN, -ONE)
    disc = b**2 - L5_QUAD_DISC_FACTOR * a * c
    ans = (-b + math.sqrt(disc)) / (L5_QUAD_DENOM_FACTOR * a)
    eq = _format_quadratic(a, b, c)
    text = f"Find the larger real root of the quadratic equation {eq}."
    code = f"a, b, c = {a}, {b}, {c}\ndisc = b**2 - 4 * a * c\n(-b + sqrt(disc)) / (2 * a)"
    return CAT_QUADRATIC_ROOT, PROMPT_TEMPLATE.format(text=text), ans, code, False


def _make_linear_system(rng):
    """Generate a non-singular 2x2 linear system asking for x + y or x * y."""
    a = _signed_nonzero(rng, L5_SYS_COEFF_ABS_MIN, L5_SYS_COEFF_ABS_MAX)
    b = _signed_nonzero(rng, L5_SYS_COEFF_ABS_MIN, L5_SYS_COEFF_ABS_MAX)
    c = _signed_nonzero(rng, L5_SYS_COEFF_ABS_MIN, L5_SYS_COEFF_ABS_MAX)
    d = _signed_nonzero(rng, L5_SYS_COEFF_ABS_MIN, L5_SYS_COEFF_ABS_MAX)
    while a * d - b * c == ZERO:
        d = _signed_nonzero(rng, L5_SYS_COEFF_ABS_MIN, L5_SYS_COEFF_ABS_MAX)
    e = rng.randint(L5_SYS_RHS_MIN, L5_SYS_RHS_MAX)
    f = rng.randint(L5_SYS_RHS_MIN, L5_SYS_RHS_MAX)
    while e == ZERO and f == ZERO:
        f = rng.randint(L5_SYS_RHS_MIN, L5_SYS_RHS_MAX)
    det = a * d - b * c
    x = (e * d - b * f) / det
    y = (a * f - e * c) / det
    ask_sum = rng.randrange(BINARY_CHOICES) == ZERO
    target_expr = "x + y" if ask_sum else "x * y"
    ans = x + y if ask_sum else x * y
    eq1 = _format_linear_eq(a, b, e)
    eq2 = _format_linear_eq(c, d, f)
    text = f"Solve the system of linear equations {eq1} and {eq2}. What is {target_expr}?"
    code = (
        f"a, b, e = {a}, {b}, {e}\n"
        f"c, d, f = {c}, {d}, {f}\n"
        f"det = a * d - b * c\n"
        f"x = (e * d - b * f) / det\n"
        f"y = (a * f - e * c) / det\n"
        f"{target_expr}"
    )
    return CAT_LINEAR_SYSTEM, PROMPT_TEMPLATE.format(text=text), ans, code, False


def _make_series(rng):
    """Generate a finite geometric series sum or finite arithmetic series sum problem."""
    if rng.randrange(BINARY_CHOICES) == ZERO:
        use_float_ratio = rng.randrange(BINARY_CHOICES) == ZERO
        if use_float_ratio:
            a = rng.randint(L5_GEO_FLOAT_A_MIN, L5_GEO_FLOAT_A_MAX)
            r = rng.choice(L5_GEO_FLOAT_RATIOS)
            n = rng.randint(L5_GEO_FLOAT_N_MIN, L5_GEO_FLOAT_N_MAX)
            r_str = _format_decimal(r, L5_GEO_RATIO_DIGITS)
            is_exact_int = False
        else:
            a = rng.randint(L5_GEO_INT_A_MIN, L5_GEO_INT_A_MAX)
            r = rng.choice(L5_GEO_INT_RATIOS)
            n = rng.randint(L5_GEO_INT_N_MIN, L5_GEO_INT_N_MAX)
            r_str = str(r)
            is_exact_int = True
        ans = sum(a * (r**k) for k in range(n))
        text = (
            f"Compute the sum of the first {n} terms of the geometric series "
            f"with first term a = {a} and common ratio r = {r_str}."
        )
        code = f"a = {a}\nr = {r_str}\nn = {n}\nsum(a * (r ** k) for k in range(n))"
        return CAT_GEOMETRIC_SERIES, PROMPT_TEMPLATE.format(text=text), ans, code, is_exact_int

    a = rng.randint(L5_ARITH_A_MIN, L5_ARITH_A_MAX)
    d = _signed_nonzero(rng, L5_ARITH_D_ABS_MIN, L5_ARITH_D_ABS_MAX)
    n = rng.randint(L5_ARITH_N_MIN, L5_ARITH_N_MAX)
    ans = sum(a + k * d for k in range(n))
    text = (
        f"Compute the sum of the first {n} terms of the arithmetic series "
        f"with first term a = {a} and common difference d = {d}."
    )
    code = f"a, d, n = {a}, {d}, {n}\nsum(a + k * d for k in range(n))"
    return CAT_ARITHMETIC_SERIES, PROMPT_TEMPLATE.format(text=text), ans, code, True


L5_PATTERNS = (_make_quadratic, _make_linear_system, _make_series)


def _make_level5(rng):
    """Generate a level-5 algebra or finite series problem."""
    return rng.choice(L5_PATTERNS)(rng)


def _is_prime(n):
    """Return True if integer n is prime."""
    return n >= L6_PRIME_MIN and all(n % d != ZERO for d in range(L6_PRIME_MIN, math.isqrt(n) + ONE))


def _make_prime_sum(rng):
    """Generate a problem asking for the sum of all prime numbers in [a, b]."""
    a = rng.randint(L6_PRIME_MIN, L6_PRIME_A_MAX)
    b = rng.randint(a + L6_PRIME_MIN_SPAN, L6_PRIME_MAX)
    ans = sum(n for n in range(a, b + ONE) if _is_prime(n))
    text = f"Compute the sum of all prime numbers from {a} to {b}, inclusive."
    code = (
        f"sum(n for n in range({a}, {b + ONE}) "
        f"if n >= 2 and all(n % d != 0 for d in range(2, isqrt(n) + 1)))"
    )
    return CAT_PRIME_SUM, PROMPT_TEMPLATE.format(text=text), ans, code, True


def _make_power_digit_sum(rng):
    """Generate a problem asking for the sum of decimal digits of a ** b."""
    a = rng.randint(L6_DIGIT_BASE_MIN, L6_DIGIT_BASE_MAX)
    while a == L6_DIGIT_BASE_SKIP:
        a = rng.randint(L6_DIGIT_BASE_MIN, L6_DIGIT_BASE_MAX)
    b = rng.randint(L6_DIGIT_EXP_MIN, L6_DIGIT_EXP_MAX)
    ans = sum(int(ch) for ch in str(a**b))
    text = f"Compute the sum of the decimal digits of {a}^{b}."
    code = f"sum(int(ch) for ch in str({a} ** {b}))"
    return CAT_POWER_DIGIT_SUM, PROMPT_TEMPLATE.format(text=text), ans, code, True


def _make_mod_pow(rng):
    """Generate a non-trivial modular exponentiation problem pow(a, b, m)."""
    a = rng.randint(L6_MOD_BASE_MIN, L6_MOD_BASE_MAX)
    b = rng.randint(L6_MOD_EXP_MIN, L6_MOD_EXP_MAX)
    m = rng.randint(L6_MOD_M_MIN, L6_MOD_M_MAX)
    while a % m in (ZERO, ONE, m - ONE):
        a = rng.randint(L6_MOD_BASE_MIN, L6_MOD_BASE_MAX)
        m = rng.randint(L6_MOD_M_MIN, L6_MOD_M_MAX)
    ans = pow(a, b, m)
    text = f"Compute ({a}^{b}) mod {m}, the remainder when {a}^{b} is divided by {m}."
    code = f"pow({a}, {b}, {m})"
    return CAT_MOD_POW, PROMPT_TEMPLATE.format(text=text), ans, code, True


def _make_divisors(rng):
    """Generate a problem asking for the count or sum of positive divisors of n."""
    n = rng.randint(L6_DIV_N_MIN, L6_DIV_N_MAX)
    if rng.randrange(BINARY_CHOICES) == ZERO:
        ans = sum(ONE for d in range(ONE, n + ONE) if n % d == ZERO)
        text = f"How many positive divisors does {n} have?"
        code = f"n = {n}\nsum(1 for d in range(1, n + 1) if n % d == 0)"
        return CAT_DIVISOR_COUNT, PROMPT_TEMPLATE.format(text=text), ans, code, True
    ans = sum(d for d in range(ONE, n + ONE) if n % d == ZERO)
    text = f"Compute the sum of all positive divisors of {n}."
    code = f"n = {n}\nsum(d for d in range(1, n + 1) if n % d == 0)"
    return CAT_DIVISOR_SUM, PROMPT_TEMPLATE.format(text=text), ans, code, True


def _make_fibonacci_mod(rng):
    """Generate a problem asking for the k-th Fibonacci number modulo m."""
    k = rng.randint(L6_FIB_K_MIN, L6_FIB_K_MAX)
    m = rng.randint(L6_FIB_M_MIN, L6_FIB_M_MAX)
    fib_a, fib_b = ZERO, ONE
    for _ in range(k):
        fib_a, fib_b = fib_b, (fib_a + fib_b) % m
    text = (
        f"Let F(0) = 0, F(1) = 1, and F(n) = F(n - 1) + F(n - 2) for n >= 2. "
        f"Compute F({k}) mod {m}."
    )
    code = f"a, b = 0, 1\nfor _ in range({k}):\n    a, b = b, (a + b) % {m}\na"
    return CAT_FIBONACCI_MOD, PROMPT_TEMPLATE.format(text=text), fib_a, code, True


L6_PATTERNS = (_make_prime_sum, _make_power_digit_sum, _make_mod_pow, _make_divisors, _make_fibonacci_mod)


def _make_level6(rng):
    """Generate a level-6 number theory or algorithmic loop problem."""
    return rng.choice(L6_PATTERNS)(rng)


def _make_binomial_prob(rng):
    """Generate an exact non-trivial binomial probability problem."""
    while True:
        n = rng.randint(L7_BINOM_N_MIN, L7_BINOM_N_MAX)
        k = rng.randint(L7_BINOM_K_MARGIN, n - L7_BINOM_K_MARGIN)
        p = rng.choice(L7_BINOM_PROBS)
        ans = math.comb(n, k) * (p**k) * ((1.0 - p) ** (n - k))
        if ans >= L7_BINOM_MIN_PROB:
            break
    p_str = _format_decimal(p, L7_BINOM_PROB_DIGITS)
    text = (
        f"In {n} independent Bernoulli trials, each with success probability {p_str}, "
        f"what is the exact probability of getting exactly {k} successes?"
    )
    code = f"n, k, p = {n}, {k}, {p_str}\ncomb(n, k) * (p ** k) * ((1 - p) ** (n - k))"
    return CAT_BINOMIAL_PROB, PROMPT_TEMPLATE.format(text=text), ans, code, False


def _make_population_stats(rng):
    """Generate a population variance or standard deviation problem over 6-10 integers."""
    length = rng.randint(L7_STAT_LEN_MIN, L7_STAT_LEN_MAX)
    xs = [rng.randint(L7_STAT_VAL_MIN, L7_STAT_VAL_MAX) for _ in range(length)]
    while len(set(xs)) < L7_STAT_MIN_UNIQUE:
        xs = [rng.randint(L7_STAT_VAL_MIN, L7_STAT_VAL_MAX) for _ in range(length)]
    mean = sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / len(xs)
    nums_str = ", ".join(str(x) for x in xs)
    if rng.randrange(BINARY_CHOICES) == ZERO:
        text = f"Compute the population variance (dividing by N) of the numbers: {nums_str}."
        code = (
            f"xs = {xs!r}\n"
            f"mean = sum(xs) / len(xs)\n"
            f"sum((x - mean) ** 2 for x in xs) / len(xs)"
        )
        return CAT_POPULATION_VAR, PROMPT_TEMPLATE.format(text=text), var, code, False
    ans = math.sqrt(var)
    text = f"Compute the population standard deviation (dividing by N) of the numbers: {nums_str}."
    code = (
        f"xs = {xs!r}\n"
        f"mean = sum(xs) / len(xs)\n"
        f"sqrt(sum((x - mean) ** 2 for x in xs) / len(xs))"
    )
    return CAT_POPULATION_STD, PROMPT_TEMPLATE.format(text=text), ans, code, False


def _make_compound_savings(rng):
    """Generate a compound savings future-value problem with recurring end-of-period deposits."""
    principal = rng.randrange(L7_SAV_PRINCIPAL_MIN, L7_SAV_PRINCIPAL_MAX + ONE, L7_SAV_PRINCIPAL_STEP)
    if rng.randrange(BINARY_CHOICES) == ZERO:
        rate_pct = rng.choice(L7_SAV_ANNUAL_RATES_PCT)
        rate_pct_str = _format_decimal(rate_pct, L7_SAV_PCT_DIGITS)
        rate_dec_str = _format_decimal(rate_pct / L7_PERCENT_BASE, L7_SAV_RATE_DIGITS)
        rate = float(rate_dec_str)
        deposit = rng.randrange(L7_SAV_ANNUAL_DEP_MIN, L7_SAV_ANNUAL_DEP_MAX + ONE, L7_SAV_ANNUAL_DEP_STEP)
        years = rng.randint(L7_SAV_YEARS_MIN, L7_SAV_YEARS_MAX)
        bal = float(principal)
        for _ in range(years):
            bal = bal * (1.0 + rate) + deposit
        text = (
            f"A savings account starts with ${principal} and earns {rate_pct_str}% interest compounded annually. "
            f"At the end of each year (after interest is added), ${deposit} is deposited. "
            f"What is the balance after {years} years?"
        )
        code = (
            f"bal = {principal}\n"
            f"r = {rate_dec_str}\n"
            f"d = {deposit}\n"
            f"for _ in range({years}):\n"
            f"    bal = bal * (1 + r) + d\n"
            f"bal"
        )
        return CAT_COMPOUND_SAVINGS, PROMPT_TEMPLATE.format(text=text), bal, code, False

    annual_rate_pct = rng.choice(L7_SAV_MONTHLY_ANNUAL_RATES_PCT)
    annual_pct_str = _format_decimal(annual_rate_pct, L7_SAV_PCT_DIGITS)
    annual_dec_str = _format_decimal(annual_rate_pct / L7_PERCENT_BASE, L7_SAV_RATE_DIGITS)
    rate = float(annual_dec_str) / L7_MONTHS_PER_YEAR
    deposit = rng.randrange(L7_SAV_MONTHLY_DEP_MIN, L7_SAV_MONTHLY_DEP_MAX + ONE, L7_SAV_MONTHLY_DEP_STEP)
    months = rng.randint(L7_SAV_MONTHS_MIN, L7_SAV_MONTHS_MAX)
    bal = float(principal)
    for _ in range(months):
        bal = bal * (1.0 + rate) + deposit
    text = (
        f"A savings account starts with ${principal} and earns {annual_pct_str}% annual interest "
        f"compounded monthly ({annual_pct_str}% / {L7_MONTHS_PER_YEAR} per month). "
        f"At the end of each month (after monthly interest is added), ${deposit} is deposited. "
        f"What is the balance after {months} months?"
    )
    code = (
        f"bal = {principal}\n"
        f"r = {annual_dec_str} / {L7_MONTHS_PER_YEAR}\n"
        f"d = {deposit}\n"
        f"for _ in range({months}):\n"
        f"    bal = bal * (1 + r) + d\n"
        f"bal"
    )
    return CAT_COMPOUND_SAVINGS, PROMPT_TEMPLATE.format(text=text), bal, code, False


def _make_committee_comb(rng):
    """Generate a committee selection combinatorics problem computing comb(n1, k1) * comb(n2, k2)."""
    group1, group2 = rng.choice(L7_COMB_GROUP_PAIRS)
    n1 = rng.randint(L7_COMB_N_MIN, L7_COMB_N_MAX)
    k1 = rng.randint(L7_COMB_K_MIN, min(n1 - ONE, L7_COMB_K_MAX))
    n2 = rng.randint(L7_COMB_N_MIN, L7_COMB_N_MAX)
    k2 = rng.randint(L7_COMB_K_MIN, min(n2 - ONE, L7_COMB_K_MAX))
    ans = math.comb(n1, k1) * math.comb(n2, k2)
    text = (
        f"A committee is formed by choosing {k1} {group1} from {n1} {group1} "
        f"and {k2} {group2} from {n2} {group2}. How many distinct committees can be formed?"
    )
    code = f"comb({n1}, {k1}) * comb({n2}, {k2})"
    return CAT_COMMITTEE_COMB, PROMPT_TEMPLATE.format(text=text), ans, code, True


L7_PATTERNS = (_make_binomial_prob, _make_population_stats, _make_compound_savings, _make_committee_comb)


def _make_level7(rng):
    """Generate a level-7 combinatorics, probability, statistics, or compound savings problem."""
    return rng.choice(L7_PATTERNS)(rng)


LEVEL_GENERATORS = {5: _make_level5, 6: _make_level6, 7: _make_level7}


def generate_hard_math_problems(count, seed, levels=DEFAULT_LEVELS) -> list[dict]:
    """Generate deterministic unique Level 5-7 programmatic Python math problems."""
    if isinstance(count, bool) or not isinstance(count, int) or count < ZERO:
        raise ValueError(f"count must be a non-negative int, got {count!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    try:
        level_tuple = tuple(levels)
    except TypeError as exc:
        raise ValueError(f"levels must be an iterable of ints in {VALID_LEVELS}, got {levels!r}") from exc
    if not level_tuple:
        raise ValueError("levels must be non-empty")
    for lvl in level_tuple:
        if isinstance(lvl, bool) or not isinstance(lvl, int) or lvl not in VALID_LEVELS:
            raise ValueError(f"level must be in {VALID_LEVELS}, got {lvl!r}")
    if count == ZERO:
        return []

    rng = random.Random(seed)
    seen = set()
    problems = []
    max_attempts = count * MAX_ATTEMPTS_MULTIPLIER
    attempts = ZERO

    while len(problems) < count and attempts < max_attempts:
        attempts += ONE
        level = level_tuple[len(problems) % len(level_tuple)]
        category, prompt, raw_val, ref_code, is_exact_int = LEVEL_GENERATORS[level](rng)
        if prompt in seen:
            continue
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            continue
        ans = float(raw_val)
        max_abs = MAX_ANSWER_ABS if is_exact_int else MAX_FLOAT_ANSWER_ABS
        if not math.isfinite(ans) or abs(ans) > max_abs:
            continue
        seen.add(prompt)
        idx = len(problems)
        problems.append(
            {
                "id": ID_TEMPLATE.format(seed=seed, level=level, idx=idx),
                "level": level,
                "category": category,
                "prompt": prompt,
                "answer": ans,
                "reference_code": ref_code,
            }
        )

    if len(problems) < count:
        raise RuntimeError(f"generated only {len(problems)} unique problems out of {count}")
    return problems
