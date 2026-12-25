"""MATH-500 expression admission and bounded symbolic grading."""

import ast
import operator
import re
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from types import ModuleType

from las_mbpp.math_code_policy import expression
from las_mbpp.releases import verify


def legacy_expression(text):
    text = text.strip()
    if not text or len(text) > 4000 or re.search(r"(?i)\b(or|answer|final|alternatively)\b", text):
        return None
    if text.startswith(r"\boxed{") and text.endswith("}"):
        text = text[7:-1].strip()
    elif text.startswith("$") and text.endswith("$"):
        text = text.strip("$").strip()
    if r"\boxed" in text or not re.fullmatch(r"[\w\\ .,+*/^=()\[\]{}%|:<>!−∞π√∪·×-]+", text):
        return None
    depth = 0
    for char in text:
        depth += (char == "{") - (char == "}")
        if not 0 <= depth <= 25:
            return None
    # Preserve the release's asymmetric interval bracket rule.
    imbalance = text.count("(") - text.count(")")
    if depth or imbalance and imbalance + text.count("[") != text.count("]"):
        return None
    return text


def symbolic(text):
    import sympy
    from sympy.parsing.sympy_parser import implicit_multiplication_application, standard_transformations, stringify_expr

    constants = {name: getattr(sympy, name) for name in ("pi", "E", "oo", "I")}
    functions = {name: getattr(sympy, name) for name in
                 ("Integer", "Float", "Rational", "Symbol", "sqrt", "sin", "cos", "tan", "log", "exp", "Abs")}
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Pow: operator.pow}
    source = stringify_expr(text.replace("^", "**"), {}, {**constants, **functions},
                            standard_transformations + (implicit_multiplication_application,))
    tree = ast.parse(source, mode="eval").body
    if sum(1 for _ in ast.walk(tree)) > 250:
        raise ValueError("Expression too large")

    def convert(node):
        if isinstance(node, ast.Name) and node.id in constants:
            return constants[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) <= 10**100:
            return sympy.sympify(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = convert(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            left, right = convert(node.left), convert(node.right)
            if isinstance(node.op, ast.Pow) and right.is_number and not abs(right) <= 100:
                raise ValueError("Exponent too large")
            return binary[type(node.op)](left, right)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in functions and not node.keywords):
            args = []
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    pattern = r"[A-Za-z][A-Za-z0-9]*" if node.func.id == "Symbol" else r"[0-9.eE+-]+"
                    if len(arg.value) > 100 or not re.fullmatch(pattern, arg.value):
                        raise ValueError("Invalid literal")
                    args.append(arg.value)
                else:
                    args.append(convert(arg))
            return functions[node.func.id](*args)
        raise ValueError("Unsupported expression")

    return convert(tree)


def grade(directory, reference, prediction):
    resource.setrlimit(resource.RLIMIT_CPU, (6, 7))
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    if not directory:
        from math_verify import parse, verify as equivalent

        if version("math-verify") != "0.8.0":
            raise RuntimeError("Expected math-verify 0.8.0")
        expected = parse("$" + reference + "$", fallback_mode="no_fallback")
        if not expected:
            return bool(prediction.strip()) and prediction.strip() == reference.strip()
        value = prediction if "$" in prediction else "$" + prediction + "$"
        actual = parse(value, fallback_mode="no_fallback")
        return bool(actual and equivalent(expected, actual))
    directory = Path(directory)
    verify("prm800k", directory)
    if version("sympy") != "1.14.0" or version("pylatexenc") != "2.10":
        raise RuntimeError("Incompatible PRM800K dependencies")
    # Do not import additional files or bytecode from the data directory.
    grading = sys.modules["grading"] = ModuleType("grading")
    for name in ("math_normalize", "grader"):
        module = ModuleType(name)
        setattr(grading, name, module)
        path = directory / f"{name}.py"
        exec(compile(path.read_bytes(), str(path), "exec"), vars(module))
    grading.grader._sympy_parse = symbolic
    return bool(grading.grader.grade_answer(prediction.replace("π", r"\pi "),
                                            reference.replace("π", r"\pi ")))
