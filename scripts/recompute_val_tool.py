"""Re-scores notebook 02's saved validation outputs with the original and with a corrected sandbox.

No generation happens here: the model outputs (raw_output) are fixed, only the code execution changes.
Usage: python scripts/recompute_val_tool.py val_gemma_tool.csv val_mamay_tool.csv
"""
import builtins, contextlib, io, math, re, sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction

import pandas as pd

OLD = {"abs": abs, "round": round, "min": min, "max": max, "sum": sum, "len": len, "int": int, "float": float, "range": range}
NEW = dict(OLD, print=print, __import__=builtins.__import__, str=str, list=list)


def frac_str(f):
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def normalize(raw):
    """Same canonical normaliser as notebooks 02/05."""
    s = re.sub(r"\s+", " ", str(raw).strip().replace("$", "").replace("\\", "").replace(" ", " ")).strip()
    m = re.fullmatch(r"(-?\d+)\s+(\d+)\s*/\s*(\d+)", s)
    if m and int(m.group(3)):
        w, n, d = map(int, m.groups())
        return frac_str(Fraction((-1 if w < 0 else 1) * (abs(w) * d + n), d))
    m = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", s)
    if m and int(m.group(2)):
        return frac_str(Fraction(int(m.group(1)), int(m.group(2))))
    try:
        d = Decimal(s.replace(" ", "").replace(",", "."))
        if not d.is_finite():
            return "0"
        t = format(d.normalize(), "f")
        if "." in t:
            t = t.rstrip("0").rstrip(".")
        return "0" if t in ("", "-0") else t
    except InvalidOperation:
        tok = re.findall(r"-?\d+\s+\d+/\d+|-?\d+/\d+|-?\d+(?:[.,]\d+)?", s)
        return normalize(tok[-1]) if tok else "0"


def dedent_block(code):
    lines = code.split("\n")
    ind = [len(l) - len(l.lstrip(" ")) for l in lines[1:] if l.strip()]
    cut = min(ind) if ind else 0
    return "\n".join([lines[0]] + [l[cut:] for l in lines[1:]])


def run(code, allowed):
    env = {"__builtins__": allowed, "Fraction": Fraction, "math": math}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code, env, env)
        v = env.get("ans")
        return None if v is None else frac_str(v) if isinstance(v, Fraction) else str(v)
    except Exception:
        return None


def clean_float(s):
    """Binary float noise from executed code (5.090000000000001 -> 5.09); integers and fractions untouched."""
    if re.fullmatch(r"-?\d+\.\d{9,}", s):
        return format(Decimal(s).quantize(Decimal("1e-9")).normalize(), "f")
    return s


def extract(raw, fixed, floats=False):
    """-> (answer, code_executed). Last ```python block first, then the 'Відповідь:' line (as in notebook 02)."""
    blocks = re.findall(r"```python\s*(.*?)```", raw, flags=re.DOTALL)
    if blocks:
        res = run(dedent_block(blocks[-1]), NEW) if fixed else run(blocks[-1], OLD)
        if res is not None:
            return normalize(clean_float(res) if floats else res), True
    m = re.findall(r"Відповідь\s*:\s*([^\n]+)", raw, flags=re.IGNORECASE)
    return (normalize(m[-1]) if m else normalize(raw)), False


rows, per_skill = [], {}
for path in sys.argv[1:]:
    name = re.sub(r"^val_|_tool\.csv$", "", path.split("/")[-1])
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    gold = d.answer.map(normalize)
    for fixed, floats in ((False, False), (True, False), (True, True)):
        out = [extract(t, fixed, floats) for t in d.raw_output]
        ok = pd.Series([a == g for (a, _), g in zip(out, gold)])
        tag = f"{name}_{'fixed+float' if floats else 'fixed' if fixed else 'nb02'}"
        d[tag + "_pred"], d[tag + "_ok"] = [a for a, _ in out], ok.values
        rows.append({"model": name, "sandbox": tag.split("_", 1)[1], "val_acc": round(ok.mean(), 4),
                     "correct": int(ok.sum()), "code_executed": round(sum(u for _, u in out) / len(out), 3)})
        per_skill[tag] = ok.groupby(d.skill.values).mean()
    rows[-1]["wrote_python_block"] = round(d.raw_output.str.contains("```python").mean(), 3)
    o, n = d[f"{name}_nb02_ok"], d[f"{name}_fixed_ok"]
    print(f"{name}: fixed sandbox turns {int((~o & n).sum())} wrong -> right and {int((o & ~n).sum())} right -> wrong")
    flips = d[o & ~n][["id", "skill", "answer", f"{name}_nb02_pred", f"{name}_fixed_pred"]]
    print(flips.to_string(index=False))

print(pd.DataFrame(rows).to_string(index=False))
ps = pd.DataFrame(per_skill).round(2)
ps.insert(0, "n", pd.read_csv(sys.argv[1], dtype=str).skill.value_counts())
ps.to_csv("per_skill_tool_nb02_vs_fixed.csv")
print(ps.sort_values(ps.columns[2]).to_string())
