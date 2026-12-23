"""Deterministic Fixed Deposit calculator used by the Products Info Agent.

The Products Info Agent instruction requires every Fixed Deposit interest,
maturity value, return and comparison calculation to be produced by the
"Atenxion Bank FD Calculator", and forbids the agent from doing the arithmetic
itself or revealing the formula. This module is that calculator: it returns
only numbers, so no formula is ever exposed to the user.

Assumption (documented, not taken from Atenxion):
    * "simple"  -> interest = principal * rate * (months / 12), paid at maturity.
    * "monthly" -> interest compounds monthly.
Change the default through the ``compounding`` argument if the bank's terms say
otherwise.
"""

from __future__ import annotations

from typing import Literal

CURRENCY = "SGD"
_COMPOUNDING_MODES = ("simple", "monthly")


def atenxion_bank_fd_calculator(
    principal: float,
    annual_rate_percent: float,
    tenure_months: float,
    compounding: Literal["simple", "monthly"] = "simple",
) -> dict:
    """Atenxion Bank FD Calculator.

    Computes the interest earned and the maturity value of an Atenxion Bank
    Fixed Deposit. Use this tool for every Fixed Deposit interest, maturity
    value, return or comparison calculation, after the applicable rate and
    terms have been retrieved with the Atenxion Bank Products N Services tool.
    The values returned here are the single source of truth: do not recompute
    them and never explain the underlying formula to the user.

    Args:
        principal: The amount placed, in SGD. Must be greater than 0.
        annual_rate_percent: The applicable annual interest rate in percent,
            for example 3.2 for 3.2% per annum.
        tenure_months: The placement tenure in months. Must be greater than 0.
        compounding: "simple" (default) pays interest once at maturity;
            "monthly" compounds the interest every month.

    Returns:
        A dict with status "ok" plus principal, annual_rate_percent,
        tenure_months, compounding, interest_earned, maturity_value and
        currency, or status "error" plus an error message when the inputs are
        not usable.
    """
    try:
        principal_value = float(principal)
        rate_value = float(annual_rate_percent)
        months_value = float(tenure_months)
    except (TypeError, ValueError):
        return {
            "status": "error",
            "currency": CURRENCY,
            "error": (
                "principal, annual_rate_percent and tenure_months must be "
                "numbers."
            ),
        }

    mode = str(compounding or "simple").strip().lower()
    if mode not in _COMPOUNDING_MODES:
        return {
            "status": "error",
            "currency": CURRENCY,
            "error": (
                f"Unsupported compounding mode '{compounding}'. "
                "Use 'simple' or 'monthly'."
            ),
        }
    if principal_value <= 0:
        return {
            "status": "error",
            "currency": CURRENCY,
            "error": "principal must be greater than 0.",
        }
    if rate_value < 0:
        return {
            "status": "error",
            "currency": CURRENCY,
            "error": "annual_rate_percent cannot be negative.",
        }
    if months_value <= 0:
        return {
            "status": "error",
            "currency": CURRENCY,
            "error": "tenure_months must be greater than 0.",
        }

    rate = rate_value / 100.0
    if mode == "monthly":
        maturity_value = principal_value * ((1.0 + rate / 12.0) ** months_value)
    else:
        maturity_value = principal_value * (1.0 + rate * (months_value / 12.0))

    interest_earned = maturity_value - principal_value

    return {
        "status": "ok",
        "currency": CURRENCY,
        "principal": round(principal_value, 2),
        "annual_rate_percent": rate_value,
        "tenure_months": months_value,
        "compounding": mode,
        "interest_earned": round(interest_earned, 2),
        "maturity_value": round(maturity_value, 2),
    }
