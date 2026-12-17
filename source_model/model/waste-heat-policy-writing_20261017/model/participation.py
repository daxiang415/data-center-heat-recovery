"""Participation with capped, one-way heat payments.

All cash flows are incremental present values on one common accounting basis.
A positive payment goes from the heat operator to a data-centre source. Grants
are nonnegative and divisible. Participation is weak (NPV >= 0).

share_interval and grant thresholds retain unrounded analytic values. Their
zero-budget branches do not divide by the budget. Constructed cash ledgers use
PARTICIPATION_TOL in the cash unit only; this is not a share tolerance. A payment
interval whose endpoints miss by at most that cash tolerance is represented by
a legal, degenerate payment point and must be read with the same ledger tolerance.
"""

from collections.abc import Sequence
import math
from numbers import Real
import sys

PARTICIPATION_TOL = 1e-7


def _number(value, name, *, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number, not bool")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if nonnegative and result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _vector(values, name, *, nonnegative=False):
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a numeric sequence")
    return [_number(value, f"{name}[{i}]", nonnegative=nonnegative)
            for i, value in enumerate(values)]


def _sum(values):
    try:
        result = math.fsum(values)
    except (OverflowError, ValueError) as exc:
        raise ValueError("cash arithmetic exceeded the finite numeric range") from exc
    if not math.isfinite(result):
        raise ValueError("cash arithmetic exceeded the finite numeric range")
    return result


def _ratio(numerator, denominator):
    result = numerator / denominator
    if not math.isfinite(result):
        raise ValueError("grant threshold exceeded the finite numeric range")
    return result


def _single(a, b, U, G=None, alpha=None):
    result = [_number(a, "a"), _number(b, "b"),
              _number(U, "U", nonnegative=True)]
    if G is not None:
        result.append(_number(G, "G", nonnegative=True))
    if alpha is not None:
        share = _number(alpha, "alpha", nonnegative=True)
        if share > 1:
            raise ValueError("alpha must be in [0, 1]")
        result.append(share)
    return result


def _requirements(a, b, U):
    return max(0.0, _sum([-a, -U])), max(0.0, -b), max(0.0, -_sum([a, b]))


def payment_interval(a, b, U, G, alpha):
    """Return feasible one-way payments, or None.

    Positive P is paid by the operator to the source. Endpoints are not rounded.
    If an otherwise empty cash interval misses by <= PARTICIPATION_TOL, return
    a point in [0, U] whose source/operator NPVs satisfy that cash tolerance.
    """
    a, b, U, G, alpha = _single(a, b, U, G, alpha)
    source_before_payment = _sum([a, alpha * G])
    operator_before_payment = _sum([b, (1.0 - alpha) * G])
    lower = max(0.0, -source_before_payment)
    upper = min(U, operator_before_payment)
    if lower <= upper:
        return lower, upper
    if _sum([lower, -upper]) > PARTICIPATION_TOL:
        return None
    point = min(U, max(0.0, lower))
    return point, point


def share_interval(a, b, U, G):
    """Return the exact-form feasible grant-share interval, or None.

    No cash tolerance is converted into a share tolerance. Only a machine-ulp
    inversion of a mathematically coincident endpoint is collapsed after the
    analytic budget test. The G=0 branch tests feasibility before any division.
    """
    a, b, U, G = _single(a, b, U, G)
    d, e, total_deficit = _requirements(a, b, U)
    required = max(total_deficit, _sum([d, e]))
    if G < required:
        return None
    if G == 0:
        return 0.0, 1.0
    lower = d / G
    upper = _sum([G, -e]) / G
    if lower > upper:
        if not math.isclose(lower, upper, rel_tol=8 * sys.float_info.epsilon,
                            abs_tol=8 * sys.float_info.epsilon):
            raise ValueError("inconsistent floating-point share endpoints")
        upper = lower
    return lower, upper


def min_grant(a, b, U, alpha):
    """Minimum total grant for a fixed share; inf means structurally infeasible."""
    a, b, U, alpha = _single(a, b, U, alpha=alpha)
    d, e, total_deficit = _requirements(a, b, U)
    if alpha == 0:
        return math.inf if d > 0 else max(total_deficit, e)
    if alpha == 1:
        return math.inf if e > 0 else max(total_deficit, d)
    return max(total_deficit, _ratio(d, alpha), _ratio(e, 1.0 - alpha))


def minimum_total_grant(a_list, b, U_list):
    """Minimum freely allocated grant for n sources and one operator.

    With d_i=(-a_i)_+, D=sum(d_i), M=sum(min(U_i,d_i)), the result is
    D+(-b)_+-min(b_+,M). Positive source surplus cannot pay the operator because
    reverse payments are prohibited. Empty source lists are permitted.
    """
    sources = _vector(a_list, "a_list")
    operator = _number(b, "b")
    limits = _vector(U_list, "U_list", nonnegative=True)
    if len(sources) != len(limits):
        raise ValueError("a_list and U_list must have equal length")
    deficits = [max(0.0, -value) for value in sources]
    deficit_total = _sum(deficits)
    transferable = _sum(min(limit, deficit) for limit, deficit in zip(limits, deficits))
    return max(0.0, _sum([deficit_total, max(0.0, -operator),
                          -min(max(0.0, operator), transferable)]))


def _ledger_inputs(a_list, b, g_sources, g_operator, U_list=None):
    sources = _vector(a_list, "a_list")
    operator = _number(b, "b")
    grants = _vector(g_sources, "g_sources", nonnegative=True)
    operator_grant = _number(g_operator, "g_operator", nonnegative=True)
    if len(sources) != len(grants):
        raise ValueError("a_list and g_sources must have equal length")
    limits = None
    if U_list is not None:
        limits = _vector(U_list, "U_list", nonnegative=True)
        if len(sources) != len(limits):
            raise ValueError("a_list and U_list must have equal length")
    return sources, operator, grants, operator_grant, limits


def _ledger(sources, operator, grants, operator_grant, payments):
    source_npv = [_sum([a, grant, payment])
                  for a, grant, payment in zip(sources, grants, payments)]
    operator_npv = _sum([operator, operator_grant] + [-p for p in payments])
    feasible = (all(value >= -PARTICIPATION_TOL for value in source_npv)
                and operator_npv >= -PARTICIPATION_TOL)
    return {"feasible": feasible, "payments": payments,
            "source_npv": source_npv, "operator_npv": operator_npv}


def directed_participation(a_list, b, g_sources, g_operator, U_list):
    """Return a minimal required one-way-payment witness and its cash ledger.

    If a cap prevents full source compensation, the returned diagnostic payment
    equals that cap and feasible is false (apart from the stated cash tolerance).
    If the operator fails at these minimal payments, larger payments cannot help.
    """
    if U_list is None:
        raise ValueError("U_list must be a numeric sequence")
    sources, operator, grants, operator_grant, limits = _ledger_inputs(
        a_list, b, g_sources, g_operator, U_list)
    payments = [min(limit, max(0.0, -_sum([a, grant])))
                for a, grant, limit in zip(sources, grants, limits)]
    return _ledger(sources, operator, grants, operator_grant, payments)


def bilateral_participation(a_list, b, g_sources, g_operator):
    """Return P_i=-a_i-g_i under unrestricted two-way payments.

    Source NPVs are zero up to floating arithmetic. Feasibility therefore depends
    on the combined NPV plus the total grant. A negative P_i pays the operator.
    """
    sources, operator, grants, operator_grant, _ = _ledger_inputs(
        a_list, b, g_sources, g_operator)
    payments = [-_sum([a, grant]) for a, grant in zip(sources, grants)]
    return _ledger(sources, operator, grants, operator_grant, payments)
