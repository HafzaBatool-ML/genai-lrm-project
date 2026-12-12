"""
Synthetic data generators (pure Python, seeded, no downloads).

Task 1  Encoder-only   : classify a problem statement as  math / code / logic
Task 2  Decoder-only   : causal LM on  Q -> <think>steps</think><answer>x</answer>
Task 3  Encoder-Decoder: compress a verbose CoT paragraph into the concise final answer
"""
import random

LABELS = ["math", "code", "logic"]

# --------------------------------------------------------------------------- Task 1
NAMES = ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Heidi"]
KINDS = ["cats", "birds", "robots", "students", "engineers", "poets", "dogs", "trees"]
PROPS = ["clever", "tall", "fast", "quiet", "old", "kind", "loud", "green"]
FUNCS = ["sum", "max", "min", "length", "reverse", "sort", "count", "mean"]
CONTS = ["list", "array", "string", "dictionary", "tuple", "queue"]


def _math(r):
    a, b, c = r.randint(2, 99), r.randint(2, 99), r.randint(2, 99)
    return r.choice([
        f"Solve for x: {a}x + {b} = {c}.",
        f"What is {a} times {b} plus {c}?",
        f"A train travels {a} km in {b} hours. What is its average speed?",
        f"Find the derivative of x^{a} + {b}x.",
        f"What is {a} percent of {b * 10}?",
        f"If {a} apples cost {b} dollars, what is the price of {c} apples?",
        f"Compute the area of a rectangle with sides {a} and {b}.",
        f"Simplify the fraction {a}/{a * r.randint(2, 5)}.",
    ])


def _code(r):
    f, ct, a, b = r.choice(FUNCS), r.choice(CONTS), r.randint(2, 99), r.randint(2, 9)
    return r.choice([
        f"Write a function that returns the {f} of a {ct}.",
        f"def f(x): return x * {b}  # what does f({a}) return in Python?",
        f"Fix the bug in this for loop over range({a}).",
        f"What is the time complexity of {f} on a {ct} of n items?",
        f"Implement a {ct} class with push and pop methods.",
        f"Why does this code raise an IndexError at index {a}?",
        f"Refactor the function to compute the {f} of a {ct} recursively.",
        f"Write a unit test for the {f} function on an empty {ct}.",
    ])


def _logic(r):
    n, k1, k2, p = r.choice(NAMES), r.choice(KINDS), r.choice(KINDS), r.choice(PROPS)
    n2, n3 = r.sample(NAMES, 2)
    return r.choice([
        f"All {k1} are {p}. {n} is one of the {k1}. Is {n} {p}?",
        f"If P then Q. P is true. What follows about Q?",
        f"{n} is taller than {n2}. {n2} is taller than {n3}. Who is the shortest?",
        f"No {k1} are {k2}. Some {p} things are {k1}. Can they be {k2}?",
        f"Either {n} or {n2} took the key. {n} was away. Who took it?",
        f"If it rains the road is wet. The road is dry. Did it rain?",
        f"Exactly one of {n}, {n2}, {n3} is lying. {n} says {n2} lies. Who can be trusted?",
        f"Every {k1} is {p}, but some {p} things are not {k2}. Is every {k1} a {k2}?",
    ])


def make_classification(n, seed=0):
    r = random.Random(seed)
    gens = {"math": _math, "code": _code, "logic": _logic}
    data = []
    for i in range(n):
        lab = LABELS[i % 3]
        data.append((gens[lab](r), LABELS.index(lab)))
    r.shuffle(data)
    return data


# --------------------------------------------------------------------------- Task 2
OPS = ["+", "-", "*"]


def _apply(x, op, y):
    return x + y if op == "+" else x - y if op == "-" else x * y


def solve_expr(a, op1, b, op2, c):
    """Evaluate `a op1 b op2 c` with precedence. Returns (steps:list[str], result:int)."""
    if op2 == "*" and op1 in "+-":           # b*c first
        t = b * c
        s1 = f"{b}*{c}={t}"
        res = _apply(a, op1, t)
        return [s1, f"{a}{op1}{t}={res}"], res
    t = _apply(a, op1, b)                     # left-to-right
    res = _apply(t, op2, c)
    return [f"{a}{op1}{b}={t}", f"{t}{op2}{c}={res}"], res


def make_reasoning_example(r, lo=1, hi=12):
    a, b, c = (r.randint(lo, hi) for _ in range(3))
    op1, op2 = r.choice(OPS), r.choice(OPS)
    steps, res = solve_expr(a, op1, b, op2, c)
    expr = f"{a}{op1}{b}{op2}{c}"
    text = f"Q:{expr}=?<think>{';'.join(steps)}</think><answer>{res}</answer>"
    return {"expr": expr, "prompt": f"Q:{expr}=?<think>", "text": text, "answer": res}


def make_lm_split(n_train, n_test, seed=0, lo=1, hi=12):
    """Train/test split with DISJOINT expressions (no leakage)."""
    r = random.Random(seed)
    seen, train, test = set(), [], []
    while len(test) < n_test:
        ex = make_reasoning_example(r, lo, hi)
        if ex["expr"] not in seen:
            seen.add(ex["expr"]); test.append(ex)
    while len(train) < n_train:
        ex = make_reasoning_example(r, lo, hi)
        if ex["expr"] not in seen:
            seen.add(ex["expr"]); train.append(ex)
    return train, test


# --------------------------------------------------------------------------- Task 3
_VERB = {"+": "plus", "-": "minus", "*": "times"}
_OPEN = ["Let's think step by step.", "Okay, let me work this out.", "Hmm, let me reason about this."]
_STEP = ["First, {x} {w} {y} gives {z}.", "Next, {x} {w} {y} equals {z}.", "So {x} {w} {y} is {z}."]
_CHECK = ["Wait, double check: {x} {w} {y} is {z}.", "Verifying, {x} {w} {y} = {z}, right."]
_CLOSE = ["That is the whole value.", "Putting it together, done.", "So I can stop here."]
MAX_SRC_CHARS = 240   # keeps <bos>+text+<eos> safely under max_seq_len=256


def make_compression_example(r, lo=1, hi=12):
    while True:
        ex = _make_compression_example(r, lo, hi)
        if len(ex["src"]) <= MAX_SRC_CHARS:
            return ex


def _make_compression_example(r, lo=1, hi=12):
    a, b, c = (r.randint(lo, hi) for _ in range(3))
    op1, op2 = r.choice(OPS), r.choice(OPS)
    steps, res = solve_expr(a, op1, b, op2, c)
    parts = [r.choice(_OPEN), f"The problem is {a} {_VERB[op1]} {b} {_VERB[op2]} {c}."]
    for s in steps:
        lhs, z = s.split("=")
        for o in "+-*":
            if o in lhs[1:]:  # skip a possible leading minus
                i = lhs.index(o, 1)
                x, y, w = lhs[:i], lhs[i + 1:], _VERB[o]
                break
        parts.append(r.choice(_STEP).format(x=x, y=y, w=w, z=z))
        if r.random() < 0.35:
            parts.append(r.choice(_CHECK).format(x=x, y=y, w=w, z=z))
    parts.append(r.choice(_CLOSE))
    return {"src": " ".join(parts), "tgt": str(res)}


def make_seq2seq_split(n_train, n_test, seed=0, lo=1, hi=12):
    r = random.Random(seed)
    data = [make_compression_example(r, lo, hi) for _ in range(n_train + n_test)]
    return data[:n_train], data[n_train:]


if __name__ == "__main__":
    print(make_classification(4)); print(make_reasoning_example(random.Random(0)))
    ex = make_compression_example(random.Random(1)); print(ex, len(ex["src"]))
