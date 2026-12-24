# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Lightweight immutable affine symbolic dimension algebra for StageGraphIR."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Union


class SymExpr:
    """Base class for immutable integer-valued symbolic dimension expressions."""

    __slots__ = ()

    @property
    def is_symbolic(self) -> bool:
        return True

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        raise NotImplementedError

    def canonical_key(self) -> tuple[Any, ...]:
        raise NotImplementedError

    def free_vars(self) -> frozenset[str]:
        raise NotImplementedError

    def min_value(self) -> int:
        return 1

    def __add__(self, other: DimLike) -> DimLike:
        if not isinstance(other, (int, SymExpr)):
            return NotImplemented
        return _make_add(self, other)

    def __radd__(self, other: DimLike) -> DimLike:
        if not isinstance(other, (int, SymExpr)):
            return NotImplemented
        return _make_add(other, self)

    def __sub__(self, other: DimLike) -> DimLike:
        if not isinstance(other, (int, SymExpr)):
            return NotImplemented
        return _make_add(self, _make_mul(-1, other))

    def __rsub__(self, other: DimLike) -> DimLike:
        if not isinstance(other, (int, SymExpr)):
            return NotImplemented
        return _make_add(other, _make_mul(-1, self))

    def __mul__(self, other: DimLike) -> DimLike:
        if not isinstance(other, (int, SymExpr)):
            return NotImplemented
        return _make_mul(self, other)

    def __rmul__(self, other: DimLike) -> DimLike:
        if not isinstance(other, (int, SymExpr)):
            return NotImplemented
        return _make_mul(other, self)

    def __floordiv__(self, other: int) -> DimLike:
        if not isinstance(other, int) or isinstance(other, bool):
            return NotImplemented
        return _make_floordiv(self, other)

    def __neg__(self) -> DimLike:
        return _make_mul(-1, self)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, SymExpr)) and not isinstance(other, bool):
            return canonical_key(self) == canonical_key(other)
        return False

    def __hash__(self) -> int:
        return hash(self.canonical_key())


DimLike = Union[int, SymExpr]


@dataclass(frozen=True, eq=False)
class SymVar(SymExpr):
    """Named positive integer symbolic dimension variable."""

    name: str
    min_val: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("SymVar name must be a non-empty string")
        if not isinstance(self.min_val, int) or self.min_val < 0:
            raise ValueError(f"SymVar min_val must be a non-negative int, got {self.min_val!r}")

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        if self.name not in bindings:
            raise KeyError(f"missing binding for symbolic dimension {self.name!r}")
        val = int(bindings[self.name])
        if val < self.min_val:
            raise ValueError(
                f"binding {self.name}={val} violates min_val={self.min_val}"
            )
        return val

    def canonical_key(self) -> tuple[Any, ...]:
        return ("var", self.name)

    def free_vars(self) -> frozenset[str]:
        return frozenset({self.name})

    def min_value(self) -> int:
        return self.min_val

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True, eq=False)
class SymAdd(SymExpr):
    """Normalized affine sum: sum(coeff_i * term_i) + const."""

    terms: tuple[tuple[int, SymExpr], ...]
    const: int = 0

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        total = self.const
        for coeff, term in self.terms:
            total += coeff * term.evaluate(bindings)
        return total

    def canonical_key(self) -> tuple[Any, ...]:
        return ("add", self.const, tuple((c, t.canonical_key()) for c, t in self.terms))

    def free_vars(self) -> frozenset[str]:
        out: set[str] = set()
        for _, term in self.terms:
            out.update(term.free_vars())
        return frozenset(out)

    def min_value(self) -> int:
        total = self.const
        for coeff, term in self.terms:
            if coeff > 0:
                total += coeff * term.min_value()
        return max(0, total)

    def __repr__(self) -> str:
        parts = []
        for coeff, term in self.terms:
            if coeff == 1:
                parts.append(repr(term))
            elif coeff == -1:
                parts.append(f"-{term!r}")
            else:
                parts.append(f"{coeff}*{term!r}")
        if self.const:
            parts.append(str(self.const))
        return "(" + " + ".join(parts) + ")"


@dataclass(frozen=True, eq=False)
class SymMul(SymExpr):
    """Normalized integer-coefficient product: coeff * prod(factors)."""

    coeff: int
    factors: tuple[SymExpr, ...]

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        total = self.coeff
        for factor in self.factors:
            total *= factor.evaluate(bindings)
        return total

    def canonical_key(self) -> tuple[Any, ...]:
        return ("mul", self.coeff, tuple(f.canonical_key() for f in self.factors))

    def free_vars(self) -> frozenset[str]:
        out: set[str] = set()
        for factor in self.factors:
            out.update(factor.free_vars())
        return frozenset(out)

    def min_value(self) -> int:
        if self.coeff <= 0:
            return 0
        total = self.coeff
        for factor in self.factors:
            total *= factor.min_value()
        return total

    def __repr__(self) -> str:
        parts = [repr(f) for f in self.factors]
        if self.coeff != 1:
            parts.insert(0, str(self.coeff))
        return "(" + "*".join(parts) + ")"


@dataclass(frozen=True, eq=False)
class SymFloorDiv(SymExpr):
    """Integer floor division by a positive constant: numer // denom."""

    numer: SymExpr
    denom: int

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        return self.numer.evaluate(bindings) // self.denom

    def canonical_key(self) -> tuple[Any, ...]:
        return ("floordiv", self.numer.canonical_key(), self.denom)

    def free_vars(self) -> frozenset[str]:
        return self.numer.free_vars()

    def min_value(self) -> int:
        return self.numer.min_value() // self.denom

    def __repr__(self) -> str:
        return f"({self.numer!r} // {self.denom})"


@dataclass(frozen=True, eq=False)
class SymAlignUp(SymExpr):
    """Align expression upward to a positive integer multiple."""

    expr: SymExpr
    multiple: int

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        val = self.expr.evaluate(bindings)
        return ((val + self.multiple - 1) // self.multiple) * self.multiple

    def canonical_key(self) -> tuple[Any, ...]:
        return ("align_up", self.expr.canonical_key(), self.multiple)

    def free_vars(self) -> frozenset[str]:
        return self.expr.free_vars()

    def min_value(self) -> int:
        val = self.expr.min_value()
        return ((val + self.multiple - 1) // self.multiple) * self.multiple

    def __repr__(self) -> str:
        return f"align_up({self.expr!r}, {self.multiple})"


@dataclass(frozen=True, eq=False)
class SymMax(SymExpr):
    """Symbolic maximum of two or more dimension expressions."""

    args: tuple[DimLike, ...]

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        return max(eval_dim(a, bindings) for a in self.args)

    def canonical_key(self) -> tuple[Any, ...]:
        return ("max", tuple(canonical_key(a) for a in self.args))

    def free_vars(self) -> frozenset[str]:
        out: set[str] = set()
        for a in self.args:
            if isinstance(a, SymExpr):
                out.update(a.free_vars())
        return frozenset(out)

    def min_value(self) -> int:
        return max(a.min_value() if isinstance(a, SymExpr) else a for a in self.args)

    def __repr__(self) -> str:
        return "max(" + ", ".join(repr(a) for a in self.args) + ")"


@dataclass(frozen=True, eq=False)
class SymMin(SymExpr):
    """Symbolic minimum of two or more dimension expressions."""

    args: tuple[DimLike, ...]

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        return min(eval_dim(a, bindings) for a in self.args)

    def canonical_key(self) -> tuple[Any, ...]:
        return ("min", tuple(canonical_key(a) for a in self.args))

    def free_vars(self) -> frozenset[str]:
        out: set[str] = set()
        for a in self.args:
            if isinstance(a, SymExpr):
                out.update(a.free_vars())
        return frozenset(out)

    def min_value(self) -> int:
        return min(a.min_value() if isinstance(a, SymExpr) else a for a in self.args)

    def __repr__(self) -> str:
        return "min(" + ", ".join(repr(a) for a in self.args) + ")"


def canonical_key(dim: DimLike) -> tuple[Any, ...]:
    if isinstance(dim, SymExpr):
        return dim.canonical_key()
    return ("const", int(dim))


def _decompose_linear(expr: DimLike) -> tuple[list[tuple[int, SymExpr]], int]:
    if isinstance(expr, int):
        return [], int(expr)
    if isinstance(expr, SymAdd):
        return list(expr.terms), expr.const
    if isinstance(expr, SymMul) and len(expr.factors) == 1:
        return [(expr.coeff, expr.factors[0])], 0
    if isinstance(expr, SymMul) and expr.coeff != 1:
        return [(expr.coeff, SymMul(1, expr.factors))], 0
    return [(1, expr)], 0


def _make_add(lhs: DimLike, rhs: DimLike) -> DimLike:
    if isinstance(lhs, int) and isinstance(rhs, int):
        return int(lhs) + int(rhs)
    lt, lc = _decompose_linear(lhs)
    rt, rc = _decompose_linear(rhs)
    const = lc + rc
    accum: dict[tuple[Any, ...], tuple[int, SymExpr]] = {}
    for coeff, term in (*lt, *rt):
        key = term.canonical_key()
        if key in accum:
            prev_c, prev_t = accum[key]
            accum[key] = (prev_c + coeff, prev_t)
        else:
            accum[key] = (coeff, term)
    terms = tuple(
        (c, t) for _, (c, t) in sorted(accum.items(), key=lambda kv: kv[0]) if c != 0
    )
    if not terms:
        return const
    if const == 0 and len(terms) == 1:
        c, t = terms[0]
        return t if c == 1 else _make_mul(c, t)
    return SymAdd(terms=terms, const=const)


def _make_mul(lhs: DimLike, rhs: DimLike) -> DimLike:
    if isinstance(lhs, int) and isinstance(rhs, int):
        return int(lhs) * int(rhs)
    # Distribute integer scalar over affine sum so 2*(A + B) canonicalizes cleanly.
    if isinstance(lhs, int) and isinstance(rhs, SymAdd):
        if lhs == 0:
            return 0
        if lhs == 1:
            return rhs
        out: DimLike = lhs * rhs.const
        for c, t in rhs.terms:
            out = _make_add(out, _make_mul(lhs * c, t))
        return out
    if isinstance(rhs, int) and isinstance(lhs, SymAdd):
        return _make_mul(rhs, lhs)

    coeff = 1
    factors: list[SymExpr] = []
    for item in (lhs, rhs):
        if isinstance(item, int):
            coeff *= int(item)
        elif isinstance(item, SymMul):
            coeff *= item.coeff
            factors.extend(item.factors)
        else:
            factors.append(item)
    if coeff == 0:
        return 0
    if not factors:
        return coeff
    sorted_factors = tuple(sorted(factors, key=lambda f: f.canonical_key()))
    if coeff == 1 and len(sorted_factors) == 1:
        return sorted_factors[0]
    return SymMul(coeff=coeff, factors=sorted_factors)


def _is_divisible_by(expr: DimLike, d: int) -> bool:
    if d <= 0:
        return False
    if d == 1:
        return True
    if isinstance(expr, int):
        return expr % d == 0
    if isinstance(expr, SymMul):
        return expr.coeff % d == 0
    if isinstance(expr, SymAlignUp):
        return expr.multiple % d == 0
    if isinstance(expr, SymAdd):
        return expr.const % d == 0 and all(c % d == 0 for c, _ in expr.terms)
    return False


def _make_floordiv(numer: DimLike, denom: int) -> DimLike:
    if denom <= 0:
        raise ValueError(f"symbolic floor division requires positive divisor, got {denom}")
    if denom == 1:
        return numer
    if isinstance(numer, int):
        return numer // denom
    if isinstance(numer, SymMul) and numer.coeff % denom == 0:
        new_coeff = numer.coeff // denom
        if new_coeff == 1 and len(numer.factors) == 1:
            return numer.factors[0]
        return SymMul(coeff=new_coeff, factors=numer.factors)
    if isinstance(numer, SymAdd) and numer.const % denom == 0 and all(
        c % denom == 0 for c, _ in numer.terms
    ):
        out: DimLike = numer.const // denom
        for c, t in numer.terms:
            out = _make_add(out, _make_mul(c // denom, t))
        return out
    return SymFloorDiv(numer=numer, denom=denom)


def align_up(expr: DimLike, multiple: int) -> DimLike:
    """Return ``ceil(expr / multiple) * multiple`` with algebraic simplification."""
    if not isinstance(multiple, int) or multiple <= 0:
        raise ValueError(f"align_up multiple must be a positive int, got {multiple!r}")
    if multiple == 1:
        return expr
    if isinstance(expr, int):
        return ((expr + multiple - 1) // multiple) * multiple
    if _is_divisible_by(expr, multiple):
        return expr
    return SymAlignUp(expr=expr, multiple=multiple)


def sym_max(*args: DimLike) -> DimLike:
    """Return simplified maximum of dimension expressions."""
    if not args:
        raise ValueError("sym_max requires at least one argument")
    flat: list[DimLike] = []
    max_const: int | None = None
    for a in args:
        if isinstance(a, SymMax):
            items = a.args
        else:
            items = (a,)
        for item in items:
            if isinstance(item, int):
                max_const = item if max_const is None else max(max_const, item)
            else:
                flat.append(item)
    dedup: dict[tuple[Any, ...], DimLike] = {}
    if max_const is not None:
        dedup[canonical_key(max_const)] = max_const
    for item in flat:
        dedup[canonical_key(item)] = item
    ordered = tuple(v for _, v in sorted(dedup.items(), key=lambda kv: kv[0]))
    if len(ordered) == 1:
        return ordered[0]
    return SymMax(args=ordered)


def sym_min(*args: DimLike) -> DimLike:
    """Return simplified minimum of dimension expressions."""
    if not args:
        raise ValueError("sym_min requires at least one argument")
    flat: list[DimLike] = []
    min_const: int | None = None
    for a in args:
        if isinstance(a, SymMin):
            items = a.args
        else:
            items = (a,)
        for item in items:
            if isinstance(item, int):
                min_const = item if min_const is None else min(min_const, item)
            else:
                flat.append(item)
    dedup: dict[tuple[Any, ...], DimLike] = {}
    if min_const is not None:
        dedup[canonical_key(min_const)] = min_const
    for item in flat:
        dedup[canonical_key(item)] = item
    ordered = tuple(v for _, v in sorted(dedup.items(), key=lambda kv: kv[0]))
    if len(ordered) == 1:
        return ordered[0]
    return SymMin(args=ordered)


def sym_product(dims: Sequence[DimLike]) -> DimLike:
    """Compute the symbolic or concrete product of a dimension sequence."""
    result: DimLike = 1
    for dim in dims:
        result = _make_mul(result, dim)
    return result


def is_symbolic_dim(dim: Any) -> bool:
    return isinstance(dim, SymExpr)


def is_symbolic_value(value: Any) -> bool:
    if isinstance(value, SymExpr):
        return True
    if isinstance(value, (tuple, list)):
        return any(is_symbolic_value(v) for v in value)
    if isinstance(value, dict):
        return any(is_symbolic_value(v) for v in value.values())
    return False


def eval_dim(dim: DimLike, bindings: Mapping[str, int]) -> int:
    if isinstance(dim, SymExpr):
        return dim.evaluate(bindings)
    return int(dim)


def eval_shape(shape: Sequence[DimLike], bindings: Mapping[str, int]) -> tuple[int, ...]:
    return tuple(eval_dim(d, bindings) for d in shape)


def eval_nested(value: Any, bindings: Mapping[str, int]) -> Any:
    if isinstance(value, SymExpr):
        return value.evaluate(bindings)
    if isinstance(value, tuple):
        return tuple(eval_nested(v, bindings) for v in value)
    if isinstance(value, list):
        return [eval_nested(v, bindings) for v in value]
    if isinstance(value, dict):
        return {k: eval_nested(v, bindings) for k, v in value.items()}
    return value


def free_vars_of(dim: DimLike) -> frozenset[str]:
    return dim.free_vars() if isinstance(dim, SymExpr) else frozenset()


_SAMPLE_POINTS = (1, 2, 3, 5, 8, 16, 33)


def sym_equal(lhs: DimLike, rhs: DimLike) -> bool:
    """Algebraic equality check with multi-point positive integer verification fallback."""
    if canonical_key(lhs) == canonical_key(rhs):
        return True
    if isinstance(lhs, int) and isinstance(rhs, int):
        return lhs == rhs
    vars_union = sorted(free_vars_of(lhs) | free_vars_of(rhs))
    if not vars_union:
        return eval_dim(lhs, {}) == eval_dim(rhs, {})
    for idx, sample in enumerate(_SAMPLE_POINTS):
        bindings = {
            name: _SAMPLE_POINTS[(idx + offset) % len(_SAMPLE_POINTS)]
            for offset, name in enumerate(vars_union)
        }
        if eval_dim(lhs, bindings) != eval_dim(rhs, bindings):
            return False
    return True


# Standard pre-defined symbolic dimension variables for staged execution.
SYM_TOKENS = SymVar("num_tokens", min_val=1)
SYM_ACTIVE_BLOCKS = SymVar("active_blocks", min_val=1)
SYM_CAPACITY_BLOCKS = SymVar("capacity_blocks", min_val=1)


__all__ = [
    "SymExpr",
    "SymVar",
    "SymAdd",
    "SymMul",
    "SymFloorDiv",
    "SymAlignUp",
    "SymMax",
    "SymMin",
    "DimLike",
    "SYM_TOKENS",
    "SYM_ACTIVE_BLOCKS",
    "SYM_CAPACITY_BLOCKS",
    "align_up",
    "sym_max",
    "sym_min",
    "sym_product",
    "is_symbolic_dim",
    "is_symbolic_value",
    "eval_dim",
    "eval_shape",
    "eval_nested",
    "canonical_key",
    "free_vars_of",
    "sym_equal",
]
