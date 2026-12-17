"""Analytical grant thresholds on fixed candidate cash accounts.

The fixed-weight threshold enumerates the 2**n operator inequalities. This is
small and exact-form for the declared two-source candidates; it is not a budget
or physical grid. All values are on one present-value basis. Returned infinity
means a structurally infeasible fixed recipient route, never a missing input.
"""
from collections.abc import Sequence
from numbers import Real
import math

WEIGHT_TOL = 1e-12


def _number(value, label, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label}: finite real required")
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{label}: finite real required") from exc
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"{label}: invalid value")
    return value


def _vector(values, label, nonnegative=False):
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValueError(f"{label}: numeric sequence required")
    return [_number(value, f"{label}[{i}]", nonnegative)
            for i, value in enumerate(values)]


def _sum(values):
    try:
        value = math.fsum(values)
    except (OverflowError, ValueError) as exc:
        raise ValueError("Nonfinite cash arithmetic") from exc
    if not math.isfinite(value):
        raise ValueError("Nonfinite cash arithmetic")
    return value


def _cash(a, b, U):
    a = _vector(a, "a")
    b = _number(b, "b")
    U = _vector(U, "U", True)
    if len(a) != len(U):
        raise ValueError("a/U lengths differ")
    return a, b, U


def _required(numerator, denominator):
    if numerator <= 0:
        return 0.
    if denominator == 0:
        return math.inf
    value = numerator/denominator
    if not math.isfinite(value):
        raise ValueError("Finite-weight threshold overflow")
    return value


def threshold(a, b, U, ws, wH):
    """Minimum nonnegative grant for fixed nonnegative shares totaling one.

    Sources receive ws[i]*G and the operator wH*G. Payments obey 0<=P_i<=U_i.
    Source caps yield (-a_i-U_i)_+/ws_i. Operator affordability is equivalent to
    b+sum(a_i for i in S)+(wH+sum(ws_i for i in S))*G >= 0 for every subset S.
    A positive deficit with a zero compensating weight returns math.inf.
    No participation cash tolerance is converted into a grant/share tolerance.
    """
    a, b, U = _cash(a, b, U)
    ws = _vector(ws, "ws", True)
    wH = _number(wH, "wH", True)
    if len(ws) != len(a) or abs(_sum(ws+[wH])-1.) > WEIGHT_TOL:
        raise ValueError("Grant weights must match sources and total one")
    result = 0.
    for ai, ui, wi in zip(a, U, ws):
        result = max(result, _required(-_sum([ai, ui]), wi))
    for mask in range(1 << len(a)):
        indices = [i for i in range(len(a)) if mask & (1 << i)]
        deficit = -_sum([b]+[a[i] for i in indices])
        weight = _sum([wH]+[ws[i] for i in indices])
        result = max(result, _required(deficit, weight))
    return result


def decomposition(a, b, U):
    """Three nested minimum freely allocated budgets, for the same candidate.

    B_bilateral fills only negative aggregate resource value. The uncapped
    directed level additionally prevents positive source surplus flowing back.
    The capped level additionally limits payments from operator to sources.
    The two premiums are differences of these same-candidate nested minima.
    """
    a, b, U = _cash(a, b, U)
    deficits = [max(0., -ai) for ai in a]
    D = _sum(deficits)
    M = _sum(min(ui, di) for ui, di in zip(U, deficits))
    R = _sum(a+[b])
    bilateral = max(0., -R)
    directed = max(0., _sum([D, -b]))
    capped = max(0., _sum([D, max(0., -b), -min(max(0., b), M)]))
    direction_premium = _sum([directed, -bilateral])
    cap_premium = _sum([capped, -directed])
    if direction_premium < -1e-7 or cap_premium < -1e-7:
        raise ArithmeticError("Nested minimum budgets are inconsistent")
    return {"B_bilateral": bilateral, "B_directed_uncapped": directed,
            "B_directed_capped": capped,
            "direction_premium": max(0., direction_premium),
            "cap_premium": max(0., cap_premium), "resource_npv": R,
            "source_deficit_total": D, "capped_transferable_deficit": M}
