"""Re-executes the model's own Python from notebook 02's validation errors with a corrected sandbox.

Notebook 02's sandbox allowed only a few builtins: `print` and `import` raised NameError/ImportError, and code blocks
indented inside list items raised IndentationError, so the parser silently fell back to the text answer.
Usage: python scripts/sandbox_bug_check.py weak_skills_errors.csv
"""
import builtins, contextlib, io, json, math, re, sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction

import pandas as pd

OLD = {"abs": abs, "round": round, "min": min, "max": max, "sum": sum, "len": len, "int": int, "float": float, "range": range}
NEW = dict(OLD, print=print, __import__=builtins.__import__, str=str, list=list)


def norm(v):
    if isinstance(v, Fraction):
        return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
    try:
        t = format(Decimal(str(v).strip().replace(",", ".")).normalize(), "f")
        return t.rstrip("0").rstrip(".") if "." in t else t
    except InvalidOperation:
        return str(v)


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
        return (norm(env["ans"]), "ok") if env.get("ans") is not None else (None, "no ans")
    except Exception as e:
        return None, type(e).__name__


df = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
rows = []
for r in df.itertuples():
    blocks = re.findall(r"```python\s*(.*?)```", r.raw_output, flags=re.DOTALL)
    old = run(blocks[-1], OLD) if blocks else (None, "no code")
    new = run(dedent_block(blocks[-1]), NEW) if blocks else (None, "no code")
    typical = [t["id"] for t in json.loads(r.typical_errors or "[]") if t["value"] == r.pred]
    rows.append({"id": r.id, "skill": r.skill, "gold": r.gold, "pred": r.pred, "old_sandbox": old[1],
                 "fixed_answer": new[0], "fixed_correct": new[0] == r.gold, "typical_error": ",".join(typical)})
out = pd.DataFrame(rows)
print(f"errors: {len(out)} | with a python block: {(out.old_sandbox != 'no code').sum()}")
print("old sandbox outcome:", out.old_sandbox.value_counts().to_dict())
print(f"become correct with the fixed sandbox: {out.fixed_correct.sum()}")
print(f"wrong answer equals a listed typical error: {(out.typical_error != '').sum()}")
print(out.groupby("skill").agg(errors=("id", "size"), fixed=("fixed_correct", "sum")).sort_values("errors", ascending=False).to_string())
