"""A bounded arithmetic interpreter. Trigonometric functions use radians."""
import ast
import math
import operator
import re

BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: math.pow,
}
FUNCTIONS = {
    name: getattr(math, name) for name in (
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sqrt", "exp",
        "log", "log2", "log10", "degrees", "radians", "floor", "ceil", "hypot",
    )
}
FUNCTIONS["abs"] = abs
CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _number(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = float(node.value)
    elif isinstance(node, ast.Name) and node.id in CONSTANTS:
        value = CONSTANTS[node.id]
    elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        value = BINARY[type(node.op)](_number(node.left), _number(node.right))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _number(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id in FUNCTIONS and not node.keywords and 1 <= len(node.args) <= 2):
        value = FUNCTIONS[node.func.id](*map(_number, node.args))
    else:
        raise ValueError("Unsupported operation")
    if not math.isfinite(value):
        raise ValueError("Non-finite value")
    return value


def _normalize(expression: str) -> str:
    """Accept thousands separators and percentages as people write them."""
    text = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    if not re.search(r"[A-Za-z]\w*\s*\(", text):  # A comma separates arguments in log(8, 2).
        text = re.sub(r"(?<![\d,.])\d{1,3}(?:,\d{3})+(?![\d,])", lambda m: m[0].replace(",", ""), text)
    number = r"(\d+(?:\.\d+)?)\s*%"
    text = re.sub(number + r"\s*of\b", r"(\1/100)*", text, flags=re.I)
    text = re.sub(number + r"(?=\s*\*)", r"(\1/100)", text)
    return re.sub(r"\*\s*" + number + r"(?!\s*[\w(])", r"*(\1/100)", text)


async def calculator(expression: str) -> str:
    if len(expression) > 200:
        raise ValueError("Expression must be at most 200 characters.")
    try:
        expr = ast.parse(_normalize(expression), mode="eval")
        if sum(1 for _ in ast.walk(expr)) > 96:
            raise ValueError("Expression too complex")
        return format(_number(expr.body), ".15g")
    except (SyntaxError, ValueError, TypeError, ArithmeticError):
        raise ValueError("Invalid expression or result outside the supported real numbers.") from None
