"""Arithmetic for the agent: a walk over the syntax tree that knows numbers and operators and
nothing else. Never `eval`: names, calls, attributes and everything not listed are refused."""

import ast
import math
import operator
from collections.abc import Callable

MAX_LENGTH = 200
# Bounds on `**`, so a short expression can't ask for a number that takes minutes to compute.
MAX_BASE = 1e9
MAX_EXPONENT = 100

Number = int | float

_BINARY: dict[type[ast.operator], Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY: dict[type[ast.unaryop], Callable[[Number], Number]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class CalculationError(ValueError):
    """The expression is not arithmetic, or has no finite result. The message is for the model."""


def _power(base: Number, exponent: Number) -> Number:
    if abs(base) > MAX_BASE or abs(exponent) > MAX_EXPONENT:
        raise CalculationError("That power is too large.")
    result = base**exponent
    if isinstance(result, complex):
        raise CalculationError("The result is not a real number.")
    return result


def _value(node: ast.expr) -> Number:
    match node:
        # `type`, not isinstance: True and False are ints to Python and not numbers here.
        case ast.Constant(value) if type(value) in (int, float):
            return value  # type: ignore[return-value]
        case ast.BinOp(left, ast.Pow(), right):
            return _power(_value(left), _value(right))
        case ast.BinOp(left, op, right) if type(op) in _BINARY:
            return _BINARY[type(op)](_value(left), _value(right))
        case ast.UnaryOp(op, operand) if type(op) in _UNARY:
            return _UNARY[type(op)](_value(operand))
    raise CalculationError(
        "Only numbers, parentheses and + - * / // % ** are allowed. Write numbers without "
        "thousands separators, units or currency signs."
    )


def calculate(expression: str) -> str:
    """The expression's value as text. Raises CalculationError."""
    if len(expression) > MAX_LENGTH:
        raise CalculationError(f"The expression is longer than {MAX_LENGTH} characters.")
    try:
        result = _value(ast.parse(expression.strip(), mode="eval").body)
        if not math.isfinite(result):
            raise CalculationError("The result is not a finite number.")
    except (SyntaxError, RecursionError, MemoryError) as error:
        raise CalculationError("That is not a valid arithmetic expression.") from error
    except ZeroDivisionError as error:
        raise CalculationError("Division by zero.") from error
    except OverflowError as error:
        raise CalculationError("The result is too large.") from error
    # Ten decimals hide binary rounding (0.1 + 0.2) and lose nothing a document states.
    return str(result) if isinstance(result, int) else f"{round(result, 10):.15g}"
